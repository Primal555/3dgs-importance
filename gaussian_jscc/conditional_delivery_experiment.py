"""G2 三场景联合阶段。固定纯语义权重，隔离保留点传输与场景覆盖的梯度。"""
from argparse import ArgumentParser
from copy import copy
from dataclasses import asdict, replace
from functools import lru_cache
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from .cli import seed_all
from .conditional_attribute_decoder import VERSION
from .context_alternation import select_parameters
from .modular_experiment import json_write
from .optimization import preserved_rng
from .prefix_feedback import Visit, coverage_pass, masked_inputs, schedule, step_gradients
from .prefix_feedback_experiment import (evaluate_scene, prepare_plan, read, retry_smaller, windows)
from .prefix_feedback_runtime import Runtime, SCENES, measure
from .progressive_attribute_channel import EIGHT_RATES, LayeredAttributeCodec, state_digest
from .progressive_attribute_evaluation import decode_cached, layout_for
from .render_validation import append_json
from .stable_raster import stable_rasterization, window_splits


CHECKS = (72, 750, 1500, 1800)
REFERENCE_LANES = 48 * 1536  # 原始 RTX A4000。PyTorch 2.3 CUDA float32 每个线程一次生成 4 个正态样本。


@lru_cache(maxsize=None)
def device_lanes(device):
    p = torch.cuda.get_device_properties(device)
    return p.multi_processor_count * (p.max_threads_per_multi_processor // 256 * 256)


class PairedCodec(LayeredAttributeCodec):
    """只在与 A4000 普通联合组配对时，按该卡原批次的采样顺序施加 AWGN。"""

    @staticmethod
    def transmit(z, snr, *, noiseless=False, generator=None, chunks=None):
        if noiseless:
            return z
        if chunks is not None:
            return torch.cat([PairedCodec.transmit(part, snr, generator=generator)
                              for part in z.split(chunks)])
        width = EIGHT_RATES[-1]*2
        n = math.prod(z.shape[:-1])*width
        if not z.is_cuda or n <= REFERENCE_LANES or device_lanes(z.device) == REFERENCE_LANES:
            return LayeredAttributeCodec.transmit(z, snr, generator=generator)
        grid = device_lanes(z.device)
        if grid < REFERENCE_LANES or z.dtype != torch.float32:
            raise ValueError('需要能够重放 A4000 单精度噪声的 GPU')
        # 额外线程的输出丢弃。每个保留线程的生成次数也与原卡相同，保证下一次掩码抽样的偏移。
        rounds = math.ceil(n / (4*REFERENCE_LANES))
        samples = torch.randn((4*rounds, grid), device=z.device, dtype=z.dtype, generator=generator)
        values = samples[:, :REFERENCE_LANES].reshape(-1)[:n].view(*z.shape[:-1], width)
        return z + values[..., :z.shape[-1]] * math.sqrt(10.**(-float(snr)/10.) / 2)


def verify_noise(device):
    """A4000 上实测的训练与验证序列。包括三个档位、短尾批以及修复掩码的随机输入。"""
    expected = {
        1000045: 'c97c7a303a32bffb867bb37d8212e57b440fb9de0e86a118e925ed2024cf6300',
        1042: '886857abb1df29890b3c8bd8b02e35b77f54b6242de8bb9767b0427c4f7692ab'}
    with preserved_rng(device):
        for seed, target in expected.items():
            torch.manual_seed(seed)
            train = seed == 1000045
            generator = None if train else torch.Generator(device=device).manual_seed(seed)
            digest = hashlib.sha256()
            for n, tier in ((16, 1), (16, 2), (16, 3), (10, 3), (1, 1), (3, 2), (14, 3)):
                shape = (n, 256)
                z = torch.zeros(*shape, (16, 48, 96)[tier-1], device=device)
                outputs = [PairedCodec.transmit(z, 10., generator=generator)]
                if train:
                    for j in range(1, tier+1):
                        outputs.extend((torch.rand(shape, device=device), torch.randint(j, shape, device=device),
                                        torch.rand(shape, device=device)))
                for tensor in outputs:
                    digest.update(tensor.contiguous().cpu().numpy().tobytes())
            if digest.hexdigest() != target:
                raise RuntimeError(f'A4000 配对序列不匹配，种子 {seed}，实测 {digest.hexdigest()}')
    return {str(k): v for k, v in expected.items()}


def upgrade(model, *, separate_geometry_tiers=False):
    """载入整个 G2 模型。仅新增条件化部分和覆盖分支从恒等映射开始。"""
    if model.layer_config.conditional_decoder:
        raise ValueError('需要原始 G2 权重')
    with preserved_rng(model.attr_mean.device):
        upgraded = PairedCodec(model.semantic, replace(model.layer_config, conditional_decoder=True,
                                                       separate_geometry_tiers=separate_geometry_tiers))
    result = upgraded.load_state_dict(model.state_dict(), strict=False)
    if result.unexpected_keys or not result.missing_keys or any(
            not k.startswith('delivery_decoder.') for k in result.missing_keys):
        raise ValueError('G2 权重存在未继承的参数')
    return upgraded.to(model.attr_mean.device).eval().requires_grad_(False)


def make_optimizer(model, lr):
    select_parameters(model, 'joint', 'mixed')
    model.semantic.eval().requires_grad_(False)
    model.delivery_decoder.select('mixed')
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)


def clip_separately(model, limit):
    # 完整场景误差也不能通过全局裁剪比例间接改变主链的更新。
    groups = ([], [])
    for k, p in model.named_parameters():
        if p.grad is not None:
            if k.startswith('semantic.'):
                raise RuntimeError('固定语义底座出现梯度')
            groups[int(k.startswith('delivery_decoder.coverage.'))].append(p)
    return tuple(float(torch.nn.utils.clip_grad_norm_(group, limit, error_if_nonfinite=True))
                 if group else 0. for group in groups)


@torch.no_grad()
def geometry_diagnostics(model):
    """记录更新后两档可训练几何参数的分离程度，便于配合分档画质定位变化。"""
    branch = model.delivery_decoder.branches['geometry']
    if branch.levels != 3:
        return {}
    distances = torch.stack([(a-b).norm() for a, b in (
        (branch.condition[1], branch.condition[2]),
        (branch.readout[1].weight, branch.readout[2].weight),
        (branch.readout[1].bias, branch.readout[2].bias))])
    return dict(geometry_q2_q3_l2=dict(zip(('condition', 'weight', 'bias'), distances.tolist())))


def training_step(rt, scene, cache, cameras, visit, step, sizes):
    seed_all(rt.settings.seed + 1000003*step)
    return step_gradients(rt.model, rt.teacher, scene, cache, cameras, rt.settings,
                          rt.scales, rt.cal, visit, step, sizes, False,
                          spatial_mixed=getattr(rt, 'spatial_mixed', False))


def profile(rt, *, training_only=False):
    """实测训练和验证的合批粒度。每项使用相同相机、噪声、原始 Morton 块及归约。"""
    scene, cache = rt.load('truck')
    model = rt.model
    before = model.identity()
    views = scene.cameras[:rt.settings.views_per_step]
    n = 12
    sample = copy(scene)
    sample.groups, sample.group_ids = scene.groups[:n], scene.group_ids[:n]
    sample.raw = scene.raw[:sum(int((ids >= 0).sum()) for ids in sample.group_ids)]
    data = cache['resident_batches'][:n]
    spatial = getattr(rt, 'spatial_mixed', False)
    profile = dict(base=rt.hash, version=VERSION, gpu=torch.cuda.get_device_name(), views=len(views),
                   spatial_mixed=spatial,
                   separate_geometry_tiers=model.layer_config.separate_geometry_tiers,
                   train_batches=n, eval_batches=96, sizes={}, timings={})
    sizes = profile['sizes']
    rt.teacher.set_scene_geometry(scene.geometry)
    model.set_scene_geometry(scene.geometry)
    from .attribute_context_layout import scene_layout
    mixed = scene_layout(sample, 3, 42+1009*4)
    if spatial:
        # 覆盖分支只保留小网络的计算图，可以独立合并更多原始批次。
        cover = copy(scene)
        cover.groups, cover.group_ids = scene.groups[:96], scene.group_ids[:96]
        cover_data = cache['resident_batches'][:96]
        sparse = scene_layout(cover, 3, 42+1009*4)
        profile['coverage_batches'] = len(cover_data)
    keys = ('coverage' if spatial else 'clean', 'q1', 'q2', 'q3', 'mixed')
    if not training_only:
        keys += ('eval1', 'eval2', 'eval3')
    for key in keys:
        grading = key.startswith('eval')
        level = 3 if key in ('mixed', 'coverage') else (1 if key == 'clean' else int(key[-1]))
        if grading:
            model.active_stage = None
            layouts = layout_for(scene, level, 42, layers=3)[:96]
            inputs = [b[..., :59+model.cfg.latent_dim] for b in cache['resident_batches'][:96]]
        def execute(groups):
            if key == 'clean':
                frozen = masked_inputs(rt.teacher, data, mixed, groups)
                return torch.cat([f.flatten() for f in frozen])
            if key == 'coverage':
                select_parameters(model, 'joint', 'mixed')
                model.semantic.eval()
                loss, _ = coverage_pass(model, rt.teacher, cover, cover_data, sparse, views,
                                         groups, rt.settings, False)
                grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
                if not grads.norm() > 0:
                    raise RuntimeError('未收到覆盖梯度')
                return torch.cat((loss.reshape(1), grads)).cpu()
            if grading:
                model.spatial_eval_groups = groups
                return decode_cached(model, scene, inputs, layouts, rt.settings.snr, 1042)[0]
            visit = Visit('joint', 'mixed' if key == 'mixed' else level, False, level, 0, 0)
            loss, stats = training_step(rt, sample, dict(resident_batches=data), views, visit, 4,
                                        dict(sizes, **{key: groups}))
            grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
            if not grads.norm() > 0 or (key == 'mixed' and 'coverage_render' not in stats):
                raise RuntimeError('未收到预期的联合梯度')
            vector = torch.cat((grads.new_tensor([loss]), grads)).cpu()
            return (vector, stats['peak_allocated_mib']) if spatial and key == 'mixed' else vector

        candidates = [32, 48, 64, 96] if grading else [4, 6, 8, 10, 12]
        if training_only:
            candidates = [2, 3, *candidates]
        if key == 'clean':
            candidates = [4, 8, 12]
        if key == 'coverage':
            candidates = [8, 16, 24, 32, 48, 64, 96]
        if key in ('q1', 'clean', 'eval1', 'coverage'):
            with preserved_rng(rt.device):
                execute(candidates[0])
        rows, size = measure(rt, key, candidates, execute, reserve=1800)
        sizes[key] = size
        profile['timings'][key] = rows
        model.zero_grad(set_to_none=True)
        json_write(rt.out/'profile_progress.json', profile)
    if model.identity() != before:
        raise RuntimeError('测速改变了权重')
    json_write(rt.out/'profile.json', profile)
    return sizes


def plan_for(rt, reference_sha):
    visits = schedule()
    indices = list(windows(rt.scenes, visits, rt.settings))
    original = prepare_plan(rt, 'control', visits, indices, {})
    if original['rotation_sha256'] != reference_sha:
        raise ValueError('相机或档位顺序与配对联合组不一致')
    n = CHECKS[-1]
    if sum(v.lane == 'joint' for v in visits) != n or any(v.lane != 'joint' for v in visits[:n]):
        raise ValueError('原始联合阶段的长度或顺序已改变')
    plan = dict(version=VERSION, source_sha256=rt.hash, source_step=rt.source['total_updates'],
                reference_rotation_sha256=reference_sha, total_updates=n, checks=list(CHECKS),
                settings=vars(rt.settings), channel=rt.model.layer_config.to_dict(),
                scene_records=rt.source['scene_records'], semantic_slot=rt.source['semantic_slot'],
                training_scenes=list(SCENES[:3]), heldout=SCENES[-1],
                grad_limit=rt.limit, wire_and_surface=original['wire_and_surface'],
                clean='frozen G2 semantic codec, clean path is checked at each validation',
                transport='retained source render, original G2 latent, attribute, local, wire and surface objectives',
                coverage='mixed only, full source render, detached inputs, separate gradient clipping',
                validation=original['validation'], noise=original['noise'])
    if getattr(rt, 'spatial_mixed', False):
        plan.update(spatial_mixed=True,
                    transport='full support mixed, update attribute_context only, original G2 losses',
                    coverage='original sparse layout, same draws and cameras, update detached coverage only',
                    checks=sorted((*CHECKS, n-3)))
    return plan, visits[:n], indices[:n]


def checkpoint(rt, plan, step, optimizer):
    if state_digest(rt.model.semantic.state_dict()) != plan['semantic_slot']['state_sha256']:
        raise RuntimeError('纯语义权重发生变化')
    folder = rt.out/'checkpoints'
    tmp = folder/'latest.tmp'
    progress = dict(step=step)
    torch.save(dict(family=VERSION, state=rt.model.state_dict(), plan=plan, progress=progress,
                    optimizer=optimizer.state_dict()), tmp)
    tmp.replace(folder/'latest.pt')
    if step in plan.get('checks', CHECKS):
        target = folder/f'step_{step:06d}.pt'
        if not target.exists():
            target.hardlink_to(folder/'latest.pt')


def validate(rt, step, sizes):
    with preserved_rng(rt.device):
        rt.model.zero_grad(set_to_none=True)
        rt.model.active_stage = None
        tag = f'step_{step:06d}'
        def run():
            for name in SCENES[:3]:
                evaluate_scene(rt, name, sizes, tag, 'validation')
            if step == CHECKS[-1]:
                for name in SCENES:
                    evaluate_scene(rt, name, sizes, 'test', 'test')
        rt.host.headroom('validation', step, rt.scenes.values())
        retry_smaller(rt, sizes, ['eval1','eval2','eval3'], run)
        json_write(rt.out/'evaluation'/f'{step:06d}.done', dict(step=step, codec_id=rt.model.identity()))


def train(rt, cfg):
    rt.spatial_mixed = cfg.spatial_mixed
    hashes = verify_noise(rt.device)
    print('A4000 training and validation noise verified', flush=True)
    rt.model = upgrade(rt.model, separate_geometry_tiers=cfg.separate_geometry_tiers)
    for name in SCENES[:3]:
        rt.load(name)
    plan, visits, ids = plan_for(rt, cfg.reference_rotation)
    plan['reference_noise_sha256'] = hashes
    planpath = rt.out/'plan.json'
    if planpath.exists() and read(planpath) != json.loads(json.dumps(plan)):
        raise ValueError('续训计划不匹配')
    json_write(planpath, plan)
    path = rt.out/'profile.json'
    measured = read(path) if path.exists() else {}
    if (measured.get('base'), measured.get('gpu'), measured.get('version'),
            measured.get('separate_geometry_tiers', False), measured.get('spatial_mixed', False)) == (
            rt.hash, torch.cuda.get_device_name(), VERSION, cfg.separate_geometry_tiers, rt.spatial_mixed):
        sizes = measured['sizes']
        if (rt.out/'runtime_sizes.json').exists():
            sizes = read(rt.out/'runtime_sizes.json')['sizes']
    else:
        with preserved_rng(rt.device):
            sizes = profile(rt)
        gc.collect()
        torch.cuda.empty_cache()
    print('profile complete', sizes, flush=True)
    if cfg.profile_only:
        return
    log, latest = rt.out/'metrics/loss.jsonl', rt.out/'checkpoints/latest.pt'
    for folder in (log.parent, latest.parent):
        folder.mkdir(exist_ok=True)
    model, start = rt.model, 0
    opt = make_optimizer(model, rt.settings.render_lr)
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if saved['family'] != VERSION or saved['plan'] != plan:
            raise ValueError('存档与训练计划不匹配')
        start = saved['progress']['step']
        model.load_state_dict(saved['state'])
        opt.load_state_dict(saved['optimizer'])
        del saved
    if log.exists():
        lines = log.read_text().splitlines()[:start]
        if len(lines) != start or any(json.loads(row)['step'] != i for i,row in enumerate(lines, 1)):
            raise ValueError('历史日志和存档不匹配')
        temp = log.with_suffix('.tmp')
        temp.write_text(''.join(line+'\n' for line in lines))
        temp.replace(log)
    if start in plan['checks'] and not (rt.out/'evaluation'/f'{start:06d}.done').exists():
        validate(rt, start, sizes)
    for step in range(start+1, len(visits)+1):
        v = visits[step-1]
        name = SCENES[v.scene]
        scene, cache = rt.load(name)
        cameras = [scene.cameras[i] for i in ids[step-1]]
        keys = ['mixed', 'coverage' if rt.spatial_mixed else 'clean'] if v.layout == 'mixed' else [f'q{v.cap}']
        rt.host.headroom('train', step, rt.scenes.values())
        t0, splits = time.perf_counter(), window_splits.get()
        loss, stats = retry_smaller(rt, sizes, keys,
            lambda: training_step(rt, scene, cache, cameras, v, step, sizes))
        norm, coverage = clip_separately(model, rt.limit)
        opt.step()
        stats.update(geometry_diagnostics(model))
        torch.cuda.synchronize()
        seconds = time.perf_counter()-t0
        append_json(log, dict(step=step, visit=asdict(v), scene=name, views=[str(c.image_name) for c in cameras],
            noise_seed=rt.settings.seed+1000003*step, layout_seed=rt.settings.seed+1009*step,
            main_loss=loss, grad_norm=norm, coverage_grad_norm=coverage, clipped=norm>rt.limit,
            coverage_clipped=coverage>rt.limit, groups={k:sizes[k] for k in keys},
            raster_splits=window_splits.get()-splits, seconds=seconds, **stats))
        print(step, name, v.layout, 'finite' if v.finite else 'awgn',
              f'loss={loss:.7g} grad={norm:.5g} coverage={coverage:.5g} '
              f'peak={stats["peak_allocated_mib"]:.0f} MiB {seconds:.2f}s', flush=True)
        if step in plan['checks'] or step%25==0 or step==1:
            checkpoint(rt, plan, step, opt)
        if step in plan['checks']:
            validate(rt, step, sizes)
    json_write(rt.out/'complete.json', dict(step=len(visits), version=VERSION, codec_id=model.identity()))


def main():
    parser = ArgumentParser()
    for arg in ('base', 'manifest', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--reference-rotation', required=True)
    parser.add_argument('--profile-only', action='store_true')
    parser.add_argument('--spatial-mixed', action='store_true',
                        help='全点混档训练收发邻域，同步用原删点布局独立训练覆盖补偿')
    parser.add_argument('--separate-geometry-tiers', action='store_true',
                        help='q2 与 q3 独立更新几何条件向量和残差输出头，保留共享的特征调制')
    cfg = parser.parse_args()
    cfg.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    seed_all(42)
    with stable_rasterization():
        train(Runtime(cfg.base, cfg.manifest, cfg.out), cfg)


if __name__ == '__main__':
    main()
