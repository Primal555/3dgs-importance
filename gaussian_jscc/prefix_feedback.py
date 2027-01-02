"""冻结后续增强层，用同一次传输的高档渲染梯度校正低档更新。"""
from collections import Counter
from dataclasses import dataclass

import torch

from .attribute_context_layout import scene_layout
from .context_alternation import phase_visits, select_parameters
from .data import to_raw
from .optimization import preserved_rng
from .perceptual_objective import PerceptualImageObjective, PerceptualMultiViewRenderTask
from .position_delivery import delivered_positions
from .progressive_attribute_evaluation import layout_for
from .progressive_attribute_experiment import batch_objective, group_render_batches
from .render_objective import MultiViewRenderTask
from .rendering import RenderReference
from .semantic_attribute_codec import attribute_objective, render_geometry_batches
from .semantic_attribute_metrics import directions_for
from .training import PhaseTimer, full_scene_step


RATIO = .5
LANES = ('joint', 'q1', 'q2', 'q3')


@dataclass(frozen=True)
class Visit:
    lane: str
    layout: object
    finite: bool
    cap: int
    upper: int
    scene: int


def schedule():
    # 与三场景邻域实验的第一轮一致。q1 的两个目标按场景、信道和布局各自轮换。
    visits, counts = [], Counter()
    for lane in LANES:
        for layout, finite, cap in phase_visits(lane, 1000, 200, 5):
            for scene in range(3):
                key = (scene, finite, layout)
                upper = 2 + counts[key] % 2 if cap == 1 else (3 if cap == 2 else 0)
                if cap == 1:
                    counts[key] += 1
                visits.append(Visit(lane, layout, finite, cap, upper, scene))
    return visits


def extend(q, cap, upper):
    # 混档中的空洞和低于本次更新档的点不动。截断高档结果后可恢复同一份原布局。
    return torch.where(q == cap, upper, q)


def combine(params, original):
    """以完整低档参数梯度为单位逐步标定，语义解码器保持原梯度。"""
    device = params[0].device
    norms = torch.zeros(3, device=device, dtype=torch.float64)
    for p, g in zip(params, original):
        if g is not None:
            norms[0] += g.square().sum()
        if p.grad is not None:
            norms[1] += p.grad.square().sum()
            if g is not None:
                norms[2] += (g*p.grad).sum()
    a, b = norms[:2].sqrt()
    if not torch.isfinite(norms).all() or a <= 0 or b <= 0:
        raise FloatingPointError(f'低档或高档反馈梯度异常 {norms}')
    w = RATIO*a/b
    actual = torch.zeros_like(a)
    for p, g in zip(params, original):
        if p.grad is None:
            p.grad = g
        else:
            p.grad.mul_(w)
            actual += p.grad.square().sum()
            if g is not None:
                p.grad.add_(g)
    return dict(main_norm=float(a), higher_norm=float(b), weight=float(w),
                actual_ratio=float(actual.sqrt()/a), cosine=float(norms[2]/(a*b)))


@torch.no_grad()
def masked_inputs(teacher, batches, layouts, groups):
    # 语义编码器冻结，局部响应目标始终由起点的语义解码器产生。
    data, tiers, chunks = group_render_batches(batches, layouts, groups)
    result = []
    for row, q, sizes in zip(data, tiers, chunks):
        f = row[..., :59]
        q = q.to(f.device)
        y = teacher.encode(f, q > 0)
        fixed = teacher.decode(y, q > 0, delivered_positions(f[..., :3], q, teacher.cfg))
        result.extend(torch.cat((f, y, fixed), -1).split(sizes))
    return result


def scene_pass(model, scene, batches, layouts, cameras, groups, forward, task, *, planes=None):
    data, tiers, chunks = group_render_batches(batches, layouts, groups)
    contexts = chunks if planes is None else [(part, planes.setdefault(i, {})) for i, part in enumerate(chunks)]
    return full_scene_step(model, list(zip(data, tiers)), scene.geometry, 10., 'replay', task,
        attr_weight=1., profile=True, **render_geometry_batches(
            model.semantic, scene, forward, contexts, batch_count=len(data)))


def clean_pass(model, scene, batches, cameras, groups):
    def forward(data, q, chunks):
        active = q > 0
        y = data[..., 59:59+model.cfg.latent_dim]
        xyz = delivered_positions(data[..., :3], q, model.cfg)
        pred = model.semantic.decode(y, active, xyz)
        return to_raw(pred[active], scene.geometry, model), pred.new_zeros(()), {}
    ref = RenderReference(scene.raw, scene.degree, scene.white_background, target='images')
    task = MultiViewRenderTask(cameras, ref, scene.degree, scene.white_background)
    return scene_pass(model, scene, batches, layout_for(scene, 1, 0), cameras, groups, forward, task)


def image_task(scene, cameras, settings, device):
    return PerceptualMultiViewRenderTask(cameras, scene.reference, scene.degree, scene.white_background,
                                        PerceptualImageObjective('mse_ssim', settings.ssim_weight, device))


def high_pass(model, scene, data, layouts, cameras, groups, settings, v, *, final_prefix=None):
    """发送模拟前缀和真实接收前缀都参与求导。这里仅使用高档渲染损失。"""
    def forward(batch, q, chunks):
        f, y = batch[..., :59], batch[..., 59:59+model.cfg.latent_dim]
        pred, _, _ = model.forward_cached(f, y, q, settings.snr, noiseless=v.finite,
                                          render_chunks=chunks, prefix_feedback=True)
        return to_raw(pred[q > 0], scene.geometry, model), pred.new_zeros(()), {}
    high = final_prefix if final_prefix is not None else [extend(q, v.cap, v.upper) for q in layouts]
    task = image_task(scene, cameras, settings, data[0].device)
    return scene_pass(model, scene, data, high, cameras, groups, forward, task)


def primary_pass(model, scene, data, layouts, cameras, groups, settings, scales, v, step, cal, cache,
                 *, full_support=False):
    centers = torch.stack([c.camera_center for c in scene.cameras]).to(data[0].device)
    model.surface_weight = cal[str(v.cap)]['surface_weight']
    model.wire_weight = cal[str(v.cap)]['weight']
    conditioned = getattr(model, 'delivery_decoder', None) is not None
    mixed = conditioned and v.layout == 'mixed'
    separate = mixed and not full_support

    def forward(batch, q, context):
        chunks, surface = context
        f, y = batch[..., :59], batch[..., 59:59+model.cfg.latent_dim]
        result = model.forward_cached(f, y, q, settings.snr, noiseless=v.finite,
                                      surface_batch=surface, render_chunks=chunks, separate_coverage=mixed)
        raw, aux, terms = batch_objective(model, scene, batch, q, cameras, scales, settings,
            response_centers=centers, response_seed=settings.seed+900001*step, reconstruction=result,
            noiseless=v.finite, render_chunks=chunks)
        if isinstance(model.active_stage, tuple) and not v.finite:
            wire = result[2]['wire_losses']
            weighted = torch.stack([cal[str(k)]['weight']*loss for k, loss in wire.items()]).mean()
            terms.update(wire_weighted=weighted)
            aux = aux + weighted
        if separate:
            compensated = to_raw(result[2]['coverage_prediction'][q > 0], scene.geometry, model)
            raw = torch.cat((raw, compensated), -1)
        if v.finite and v.lane == 'joint' and not conditioned:
            active = q > 0
            clean = model.semantic.decode(y, active, delivered_positions(f[..., :3], q, model.cfg))
            target = batch[..., 59+model.cfg.latent_dim:]
            anchor, _ = attribute_objective(clean[active], target[active], scene.geometry, model,
                                             directions_for(scene, f, active, cameras), scales)
            aux = aux + .02*anchor
            terms.update(semantic_anchor=anchor)
        return raw, aux, terms

    if separate:
        from .conditional_render import paired_task
        task = paired_task(scene, layouts, cameras, settings, data[0].device)
    else:
        task = image_task(scene, cameras, settings, data[0].device)
    # 只有删点才改变几何邻域。保留所有点的混档可复用同分片的单档平面。
    planes = {} if v.layout == 'mixed' and not full_support else cache.setdefault(('g2', groups), {})
    loss, stats = scene_pass(model, scene, data, layouts, cameras, groups, forward, task, planes=planes)
    stats.update({key: task.stats[key] for key in ('image_mse', 'image_ssim_loss')})
    if separate:
        stats.update({key: task.stats[key] for key in (
            'transport_render', 'coverage_render', 'full_before_mse', 'full_after_mse')})
    return loss, stats


def coverage_pass(model, teacher, scene, batches, layouts, cameras, groups, settings, finite):
    """删点改变了语义编码和邻域。重新收包一次，反传只保留覆盖网络的计算图。"""
    device = batches[0].device
    timer = PhaseTimer(device, True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model.requires_grad_(False)
    model.delivery_decoder.coverage.requires_grad_(True)
    data, tiers, chunks = group_render_batches([b[..., :59] for b in batches], layouts, groups)
    rows = []
    for features, q, parts in zip(data, tiers, chunks, strict=True):
        q = q.to(device)
        active = q > 0
        with torch.no_grad():
            y = teacher.encode(features, active)
        _, _, details = model.forward_cached(features, y, q, settings.snr, noiseless=finite,
                                             render_chunks=parts, separate_coverage=True)
        rows.append(to_raw(details['coverage_prediction'][active], scene.geometry, model))
        del details
    raw = torch.cat(rows)
    del rows, data
    timer.mark('codec_forward_seconds')
    task = image_task(scene, cameras, settings, device)
    leaf = raw.detach().requires_grad_()
    loss = task.backward_scene(leaf)
    if not torch.isfinite(leaf.grad).all():
        raise FloatingPointError('覆盖分支的整场渲染梯度异常')
    timer.mark('coverage_render_seconds')
    raw.backward(leaf.grad)
    timer.mark('coverage_backward_seconds')
    stats = dict(retained_gaussians=len(raw), codec_batches=len(chunks),
                 image_mse=task.stats['image_mse'], **timer.values)
    if device.type == 'cuda':
        stats.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
    return loss, stats


def spatial_mixed_gradients(model, teacher, scene, cache, cameras, settings, scales, cal, v, step, sizes):
    """同次布局抽样、同一组噪声。全点混档更新邻域，原始稀疏收包更新覆盖。"""
    batches = cache['resident_batches']
    seed = settings.seed + 1009*step
    full = scene_layout(scene, v.cap, seed, retain_all=True)
    sparse = scene_layout(scene, v.cap, seed)
    # 主链沿用单档训练的全点语义缓存。共享码字映射和语义读出不接受混档梯度。
    model.requires_grad_(False)
    model.attribute_context.requires_grad_(True)
    with preserved_rng(batches[0].device):
        loss, stats = primary_pass(model, scene, batches, full, cameras, sizes['mixed'], settings,
                                   scales, v, step, cal, cache, full_support=True)
    coverage, report = coverage_pass(model, teacher, scene, batches, sparse, cameras, sizes['coverage'],
                                     settings, v.finite)
    model.attribute_context.requires_grad_(True)
    stats.update(transport_render=stats['render_loss'], coverage_render=float(coverage),
                 coverage_stats=report, full_after_mse=report['image_mse'])
    if 'peak_allocated_mib' in report:
        stats['peak_allocated_mib'] = max(stats['peak_allocated_mib'], report['peak_allocated_mib'])
    return float(loss + coverage), stats


def step_gradients(model, teacher, scene, cache, cameras, settings, scales, cal, v, step, sizes, feedback,
                   *, spatial_mixed=False):
    """两组共用相同训练输入和随机流。附加分支不消耗下一步的噪声。"""
    model.zero_grad(set_to_none=True)
    model.set_scene_geometry(scene.geometry)
    teacher.set_scene_geometry(scene.geometry)
    select_parameters(model, v.lane, v.layout)
    conditioned = getattr(model, 'delivery_decoder', None) is not None
    if spatial_mixed and not conditioned:
        raise ValueError('分离混档训练需要条件解码器')
    if conditioned:
        if v.lane != 'joint' or feedback:
            raise ValueError('条件解码器使用独立的联合训练轮换')
        model.semantic.eval().requires_grad_(False)
        model.delivery_decoder.select(v.layout)
        if spatial_mixed and v.layout == 'mixed':
            return spatial_mixed_gradients(model, teacher, scene, cache, cameras, settings, scales,
                                           cal, v, step, sizes)
    all_data = cache['resident_batches']
    device = all_data[0].device
    layout_seed = settings.seed + 1009*step
    if v.layout == 'mixed':
        layouts = scene_layout(scene, v.cap, layout_seed)
        data = masked_inputs(teacher, all_data, layouts, sizes['clean'])
    else:
        layouts = layout_for(scene, v.cap, layout_seed, layers=3)
        data = all_data
    grad = {}
    if feedback and v.upper:
        # 先反传高档，随后主链从同一 RNG 状态抽取前缀噪声和相同的低档修复掩码。
        model.semantic.semantic_decoder.requires_grad_(False)
        with preserved_rng(device):
            high, report = high_pass(model, scene, data, layouts, cameras,
                                     sizes[f'h{v.cap}{v.upper}'], settings, v)
        params = [p for p in model.parameters() if p.requires_grad]
        extra = [p.grad for p in params]
        model.zero_grad(set_to_none=True)
        model.semantic.semantic_decoder.requires_grad_(v.lane == 'joint')
        grad = dict(tier=v.upper, loss=float(high), stats=report)
    key = 'mixed' if v.lane == 'joint' and v.layout == 'mixed' else f'q{v.cap}'
    loss, stats = primary_pass(model, scene, data, layouts, cameras, sizes[key], settings, scales, v, step, cal, cache)
    if grad:
        main = [p.grad for p in params]
        for p, g in zip(params, extra):
            p.grad = g
        grad.update(combine(params, main))
        stats.update(feedback=grad)
    if v.lane == 'joint' and not conditioned:
        photo, report = clean_pass(model, scene, all_data, cameras, sizes['clean'])
        stats.update(clean_photo_mse=float(photo), clean_stats=report)
        loss = loss + photo
    return float(loss), stats
