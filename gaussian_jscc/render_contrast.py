"""用冻结参照的真实属性误差生成同点候选，只通过训练视角给当前档单侧增加梯度。"""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .attribute_neighborhood import neighborhood
from .codeword_pairs import FIELDS
from .data import to_features, to_raw
from .optimization import preserved_rng
from .position_delivery import delivered_positions


SCALES = (.25, .5, 1., 2.)
VIEWS = 4
RATIO = .10
DB = 10.
SIGMA = math.sqrt(.5*10**(-DB/10))


def protocol(side, path):
    with Path(path).open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    tx = side in ('tx', 'tx_multi')
    plan = dict(side=side, reference_sha256=sha, fields=list(FIELDS), noise_db=DB,
                pairs='one retained current-tier point per sampled Morton block, single attribute',
                magnitudes=list(SCALES), selection='nearest to d/(2 sigma) in [0.5, 2] on frozen reference',
                source='training PLY and four current training views, same active rows in both states',
                sampling='one in four AWGN bootstrap visits per scene/layout plus all AWGN render visits'
                         if tx else 'all AWGN render visits, ordinary bootstrap',
                objective='capped source RGB impact times binary AWGN confusion of normalized attribute prefix'
                          if tx else 'independent rendering variance and shared-noise source contrast fidelity',
                gradient_ratio_limit=RATIO, gradient_scope='current '+side+' only before main clipping',
                balance=('sqrt RGB energy capped at 3x positive median, lower total strength when one pair exceeds 25%'
                         if tx else 'half of the gradient budget each for variance and detail on changed pixels'),
                inference='no changes')
    if side == 'tx_multi':
        plan.update(pairs='one visible current-tier Gaussian per sampled view, four training views',
                    candidates=['original', 'opacity', 'scale', 'rotation', 'dc or sh with equal probability'],
                    source='fixed retained PLY per view, replace one source point or its entire recovered block',
                    noise='independent AWGN per candidate through the current full attribute receiver',
                    objective='rendered squared RGB distance, cost-weighted competing odds',
                    balance='temperature = median positive pair SSE, scale loss by temperature, '
                            'wrong odds weighted by relative source RGB L2 capped at 3')
    return plan


def reference_model(path, plan, device):
    from .displacement_evaluation import restore_attribute_state
    from .progressive_attribute_experiment import _same_q1_inputs
    from .codeword_separation import trained_tier
    with Path(path).open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != plan['render_contrast']['reference_sha256']:
            raise ValueError('属性扰动参照文件发生变化')
        stream.seek(0)
        state = torch.load(stream, map_location='cpu', weights_only=True)
    ref = state['plan']
    if (ref['channel'] != plan['channel'] or not _same_q1_inputs(ref, plan)
            or any(ref.get(k) != plan.get(k) for k in ('wire_repair', 'local_response', 'schedule',
                       'attribute_context', 'render_stability', 'objective', 'bootstrap_objective'))
            or any(k in ref for k in ('noise_render_feedback', 'render_contrast', 'wire_recalibration',
                                       'surface_consistency')) or trained_tier(state)[0] != 3):
        raise ValueError('扰动参照需要同一语义底座、场景划分及原始空间交互组三档权重')
    with preserved_rng(device):
        return restore_attribute_state(state, {}, device)


def perturb(source, finite, noisy, fields, factors):
    """以带噪和有限符号无噪声恢复的差值为单位。旋转在源四元数切空间内变化并保持单位长度。"""
    cols = torch.zeros(len(FIELDS), source.size(-1), dtype=torch.bool, device=source.device)
    for index, col in enumerate(FIELDS.values()):
        cols[index, col] = True
    change = noisy-finite
    rot = source[:, 7:11]
    def align(value):
        r = value[:, 7:11]
        return torch.where((r*rot).sum(-1, keepdim=True) < 0, -r, r)
    tangent = align(noisy)-align(finite)
    change[:, 7:11] = tangent-rot*(rot*tangent).sum(-1, keepdim=True)
    delta = (change*factors[:, None]).masked_fill(~cols[fields], 0.)
    # 限制极端解码残差。对数尺度最多翻倍，避免制造超大椭球。
    delta[:, 3:4].clamp_(-2., 2.)
    delta[:, 4:7].clamp_(-math.log(2.), math.log(2.))
    out = source+delta
    q = F.normalize(out[:, 7:11], dim=-1)
    pivot = q.gather(1, q.abs().argmax(-1, keepdim=True))
    out[:, 7:11] = torch.where((fields == 2)[:, None], torch.where(pivot < 0, -q, q), rot)
    return out


@dataclass
class Pairs:
    features: torch.Tensor
    changed: torch.Tensor
    tiers: torch.Tensor
    rows: torch.Tensor
    slots: torch.Tensor
    fields: torch.Tensor
    targets: torch.Tensor
    reference_distance: torch.Tensor
    cameras: list


def physical_choice(distances):
    """优先选入敏感区间的真实波形，区间内选最接近一次观测误差的量级。"""
    x = distances/(2*SIGMA)
    priority = (.5-x).clamp_min(0)+(x-2.).clamp_min(0)
    return (priority+x.new_tensor(SCALES).log2().abs()[:, None]*1.e-5).argmin(0)


def visible_points(scene, features, cameras):
    points = scene.geometry.denormalize(features[..., :3])
    cams = [cameras[k] for k in torch.randperm(len(cameras))[:VIEWS].tolist()]
    visible = []
    for cam in cams:
        matrix = cam.full_proj_transform.to(features.device)
        clip = points @ matrix[:3]+matrix[3]
        visible.append((clip[..., 3] > .2) & (clip[..., :2].abs().amax(-1) < clip[..., 3]))
    return cams, torch.stack(visible)


@torch.no_grad()
def propose(ref, scene, features, q, block_ids, cameras, tier):
    device = features.device
    ref.set_scene_geometry(scene.geometry)
    xyz = delivered_positions(features[..., :3], q, ref.cfg)
    indices = block_ids[:, None]*ref.cfg.block_size + torch.arange(q.shape[1], device=device)
    cams, visible = visible_points(scene, features, cameras)
    valid = (q == tier) & visible.any(0)
    keep = valid.any(1)
    if not bool(keep.any()):
        return None
    f, q, xyz, indices = [x[keep] for x in (features, q, xyz, indices)]
    slots = torch.rand(q.shape, device=device).masked_fill(~valid[keep], -1.).argmax(-1)
    fields = (torch.randperm(len(q), device=device)+torch.randint(len(FIELDS), (), device=device)) % len(FIELDS)
    return field_pairs(ref, scene, f, q, xyz, indices, slots, fields, cams)


@torch.no_grad()
def field_pairs(ref, scene, f, q, xyz, indices, slots, fields, cams):
    device = f.device
    ids = torch.arange(len(q), device=device)
    src = scene.raw[indices[ids, slots].cpu()].to(device)
    graph = neighborhood(ref.neighbor, xyz, q > 0)

    def send(x):
        return ref.encode(ref.semantic.encode(x, q > 0), q, DB, xyz=xyz, graph=graph)

    z, g = send(f)
    def decode(rx, variance):
        y, _ = ref.receive(rx, g, q, xyz, DB, noise_variance=variance, graph=graph)
        return to_raw(ref.semantic.decode(y, q > 0, xyz)[ids, slots], scene.geometry, ref)

    finite = decode(z, 0.)
    noisy = decode(ref.transmit(z, DB), SIGMA**2)
    proposals, distances = [], []
    for factor in SCALES:
        target = perturb(src, finite, noisy, fields, src.new_full((len(src),), factor))
        changed = f.clone()
        changed[ids, slots] = to_features(target, scene.geometry, ref)[0]
        other, _ = send(changed)
        distances.append((other-z).flatten(1).norm(dim=1))
        proposals.append(target)
    d = torch.stack(distances)
    choice = physical_choice(d)
    target = torch.stack(proposals)[choice, ids]
    changed = f.clone()
    changed[ids, slots] = to_features(target, scene.geometry, ref)[0]
    return Pairs(f, changed, q, indices, slots, fields, target, d[choice, ids], cams)


def encode_pair(model, pair):
    q = pair.tiers
    xyz = delivered_positions(pair.features[..., :3], q, model.cfg)
    graph = neighborhood(model.neighbor, xyz, q > 0)
    with torch.no_grad():
        ya, yb = [model.semantic.encode(f, q > 0) for f in (pair.features, pair.changed)]
    def send(y):
        return model.encode(y, q, DB, xyz=xyz, graph=graph)
    return send(ya), send(yb), graph, xyz


def retained_source(scene, indices, tiers, layouts):
    """渲染阶段按本次混档布局取点。预训练只在抽到的块内应用 q0。"""
    device = tiers.device
    if layouts is None:
        keep = torch.ones(len(scene.raw), dtype=torch.bool, device=device)
        valid = indices < len(keep)
        keep[indices[valid]] = tiers[valid] > 0
    else:
        keep = torch.cat([q.flatten() for q in layouts])[:len(scene.raw)].to(device) > 0
    remap = keep.long().cumsum(0)-1
    if not keep[indices[tiers > 0]].all():
        raise ValueError('辅助渲染的有效点与实际布局不一致')
    return scene.raw.to(device)[keep], remap


def source_rows(scene, pair, layouts):
    source, remap = retained_source(scene, pair.rows, pair.tiers, layouts)
    rows = pair.rows[pair.tiers > 0]
    slots = pair.rows.gather(1, pair.slots[:, None]).flatten()
    return source, remap[rows], remap[slots]


def image(raw, cam, scene):
    from .rendering import render
    return render(raw, cam, scene.degree, scene.white_background)


@torch.no_grad()
def source_impacts(source, slots, pair, scene):
    # 逐点对真实源图渲染，不把多个点在同一张图上的变化分摊给各点。
    refs = [image(source, cam, scene) for cam in pair.cameras]
    changes = []
    for slot, target in zip(slots.tolist(), pair.targets, strict=True):
        row = source[slot].clone()
        try:
            source[slot] = target
            changes.append(torch.stack([(image(source, cam, scene)-ref).square().sum()
                                        for cam, ref in zip(pair.cameras, refs)]).mean())
        finally:
            source[slot] = row
    return torch.stack(changes)


def distance_loss(za, zb, effect):
    # 平方根削弱异常值，限制单个高斯相对于可见样本中位数的权重。
    w = effect.detach().sqrt()
    scale = w[w > 0].median().clamp_min(1.e-12)
    w = (w/scale).clamp_max(3.)
    w = w/w.sum().clamp_min(1.e-12)
    d = (za-zb).flatten(1).norm(dim=1)
    tail = .5*torch.erfc(d/(2*math.sqrt(2)*SIGMA))
    return (tail*w).sum(), d.detach(), w


def sender(model, scene, pair, layouts, metrics):
    source, _, slots = source_rows(scene, pair, layouts)
    effect = source_impacts(source, slots, pair, scene)
    visible = effect > 0
    metrics['visible_pairs'] = int(visible.sum())
    if not visible.any():
        return {}
    (za, _), (zb, _), _, _ = encode_pair(model, pair)
    loss, dist, weight = distance_loss(za, zb, effect)
    delta = (za.detach()-zb.detach()).square()
    start = model.prefix_widths[model.active_stage-1]
    own = delta[torch.arange(len(delta), device=delta.device), pair.slots].sum(1)
    total = delta.sum((1, 2)).clamp_min(1.e-12)
    x = dist/(2*SIGMA)
    metrics.update(distance_median=float(dist[visible].median()), max_weight=float(weight.max()),
        sensitive_weight=float(weight[((x >= .5) & (x <= 2.))].sum()),
        current_share=float((weight*delta[..., start:].sum((1, 2))/total).sum()),
        own_share=float((weight*own/total).sum()))
    return dict(confusion=loss)


def receive_variants(model, pair, scene):
    from .budgeted_allocation_kernel import rng_state, set_rng
    with torch.no_grad():
        (za, ga), (zb, gb), graph, xyz = encode_pair(model, pair)
        n1, n2 = [model.transmit(torch.zeros_like(za), DB) for _ in range(2)]
        state = rng_state(za.device)

    def decode(z, gain):
        # 三次解码的邻居屏蔽和查询跳过完全相同。
        set_rng(state, za.device)
        y, _ = model.receive(z, gain, pair.tiers, xyz, DB, graph=graph, noise_variance=SIGMA**2)
        f = model.semantic.decode(y, pair.tiers > 0, xyz)
        return to_raw(f[pair.tiers > 0], scene.geometry, model)

    return torch.stack([decode(za+n1, ga), decode(za+n2, ga), decode(zb+n1, gb)])


def receiver_terms(a, second, changed, target):
    # 共同的像素集合只由源图变化决定。避免改变传输结果就能降低样本权重。
    mask = target.ne(0).any(0)
    variance = .5*(a-second).square()
    detail = (changed-a-target).square()
    return torch.stack([(v*mask).sum() for v in (variance, detail)]), mask.sum()*a.shape[0]


def receiver(model, scene, pair, layouts, metrics):
    source, rows, slots = source_rows(scene, pair, layouts)
    blocks = receive_variants(model, pair, scene)
    parts = torch.zeros_like(blocks.detach()).unsqueeze(0).repeat(2, 1, 1, 1)
    totals, count = source.new_zeros(2), source.new_zeros(())
    for cam in pair.cameras:
        with torch.no_grad():
            target = image(source.index_copy(0, slots, pair.targets), cam, scene)-image(source, cam, scene)
            if not target.ne(0).any():
                continue
            views = [image(source.index_copy(0, rows, b), cam, scene) for b in blocks.detach()]
        values = torch.stack(views).requires_grad_()
        terms, n = receiver_terms(*values.unbind(), target)
        totals += terms.detach()
        count += n
        gradients = [torch.autograd.grad(v, values, retain_graph=True)[0] for v in terms.unbind()]
        # 每次只保留一份整场渲染图的反传工作区，跨视角只累加抽样块的梯度。
        for j, b in enumerate(blocks.detach()):
            raw = b.requires_grad_()
            obs = image(source.index_copy(0, rows, raw), cam, scene)
            # A1 同时出现在两项损失中，A2 仅影响方差，B1 仅影响细节。
            active = ((0, 1), (0,), (1,))[j]
            for k in active:
                parts[k, j] += torch.autograd.grad(obs, raw, gradients[k][j], retain_graph=k != active[-1])[0]
            del obs, raw
    metrics['rgb_values'] = int(count)
    if not count:
        return {}
    # 前向值为实际像素均值，反向值为逐视角回放累计的精确向量雅可比积。
    return {name: (value+((blocks-blocks.detach())*grad).sum())/count
            for name, value, grad in zip(('variance', 'detail'), totals, parts)}


def side_parameters(model, side):
    i = model.active_stage-1
    context = model.attribute_context[i]
    modules = ((model.encoders[i], context.sender) if side in ('tx', 'tx_multi') else
               (model.decoders[i], context.receiver, model.wire_repair.layers[i]))
    return tuple(p for m in modules for p in m.parameters() if p.requires_grad and p.grad is not None)


def augment(terms, params, metrics):
    """以主梯度为尺度，先分项量范数，最后一次性合并。极弱的梯度不强行放大。"""
    if not terms:
        metrics['gradient_ratio'] = 0.
        return
    base = torch.cat([p.grad.detach().flatten() for p in params])
    total = torch.zeros_like(base)
    norm = base.norm()
    limit = RATIO*min(1., .25/max(metrics.get('max_weight', 0.), 1.e-12))
    metrics['limit'] = limit
    for i, (name, value) in enumerate(terms.items()):
        gradients = torch.autograd.grad(value, params, allow_unused=True, retain_graph=i+1 < len(terms))
        extra = torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                           for p, g in zip(params, gradients)])
        unit_norm = extra.norm()
        coefficient = (limit/len(terms))*norm/unit_norm.clamp_min(1.e-8)
        total.add_(extra*coefficient)
        metrics[name] = dict(loss=float(value.detach()), norm=float(unit_norm), weight=float(coefficient),
                             cosine=float(torch.dot(base, extra)/(norm*unit_norm).clamp_min(1.e-20)))
    if not torch.isfinite(total).all():
        raise FloatingPointError('渲染对比监督出现非有限梯度')
    metrics.update(main_norm=float(norm), gradient_ratio=float(total.norm()/norm.clamp_min(1.e-20)),
                   cosine=float(torch.dot(base, total)/(norm*total.norm()).clamp_min(1.e-20)))
    for p, g in zip(params, total.split([p.numel() for p in params])):
        p.grad.add_(g.view_as(p))


def update(model, reference, scene, cameras, side, seed, *, sample=None, layouts=None):
    """在主损失回传后调用，使用同次训练的布局。独立随机流不会改变下次噪声或相机。"""
    device = next(model.parameters()).device
    metrics = dict(side=side, seed=seed)
    with preserved_rng(device):
        torch.manual_seed(seed)
        if layouts is not None:
            i = int(torch.randint(len(layouts), ()))
            features, q = scene.groups[i], layouts[i]
            ids = torch.arange(len(q))+i*scene.record['blocks_per_batch']
        else:
            features, q, ids = sample
            # 采样跨越两个训练轮次时同一块可能被抽到两次。
            unique = list(dict.fromkeys(ids))
            rows = [ids.index(k) for k in unique]
            features, q, ids = features[rows, :, :59], q[rows], torch.tensor(unique)
        if side == 'tx_multi':
            from .render_candidates import sender_competition
            terms = sender_competition(model, reference, scene, features.to(device), q.to(device),
                                       ids.to(device), cameras, layouts, metrics)
            augment(terms, side_parameters(model, side), metrics)
            return metrics
        pair = propose(reference, scene, features.to(device), q.to(device),
                       ids.to(device), cameras, model.active_stage)
        if pair is None:
            return dict(metrics, samples=0, gradient_ratio=0.)
        metrics.update(samples=len(pair.tiers), fields=torch.bincount(pair.fields, minlength=len(FIELDS)).tolist(),
                       reference_median=float(pair.reference_distance.median()),
                       views=[str(c.image_name) for c in pair.cameras])
        objective = sender if side == 'tx' else receiver
        terms = objective(model, scene, pair, layouts, metrics)
        augment(terms, side_parameters(model, side), metrics)
    return metrics
