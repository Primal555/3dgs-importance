"""联合阶段验证。全 q2 和全 q3 共用码字前缀、噪声及语义解码邻域。"""
from contextlib import contextmanager
import gc
import math
import time

import torch

from .attribute_neighborhood import neighborhood
from .context_wire_calibration import check_endpoint
from .data import to_raw
from .modular_experiment import json_write
from .optimization import preserved_rng
from .position_delivery import delivered_positions
from .prefix_feedback_experiment import score
from .prefix_feedback_runtime import MIB
from .progressive_attribute_channel import spatial_batches
from .progressive_attribute_evaluation import decode_cached, layout_for
from .semantic_attribute_codec import reuse_decoder_geometry
from .stable_raster import window_splits


TIERS = (2, 3)
RESERVE_MIB = 1331


@contextmanager
def _validation(rt, name):
    model = rt.model
    flags = [(m, m.training) for m in model.modules()]
    stage = model.active_stage
    groups = getattr(model, 'spatial_eval_groups', None)
    with preserved_rng(rt.device):
        try:
            model.eval()
            model.active_stage = None
            check_endpoint(model)
            if (model.delivery_decoder is None or model.protection is not None
                    or model.layer_config.spatial_variant != 'split'):
                raise ValueError('需要三档双分支 G2 条件解码模型')
            scene, cache = rt.load(name)
            model.set_scene_geometry(scene.geometry)
            data = [x[..., :59+model.cfg.latent_dim] for x in cache['resident_batches']]
            yield scene, data, layout_for(scene, 3, rt.settings.seed+700001, layers=3)
        finally:
            for m, training in flags:
                m.training = training
            model.active_stage = stage
            if groups is None:
                vars(model).pop('spatial_eval_groups', None)
            else:
                model.spatial_eval_groups = groups


def _conditions(cfg):
    seed = cfg.seed + 1000
    return [('finite_noiseless', 0, seed)] + [('awgn', i, seed+i) for i in range(cfg.trials)]


def _decode_batch(model, scene, batch, q, first, chunks, snr, draws, buffers, stats, offset):
    active = q > 0
    ids = active.flatten().nonzero(as_tuple=True)[0]
    target = batch[..., 59:]
    xyz = delivered_positions(batch[..., :3], q, model.cfg)
    graph = neighborhood(model.neighbor, xyz, active)
    z, scales = model.encode(target, q, snr, first_block=first, xyz=xyz, graph=graph)
    energy = {tier: z[..., :model.prefix_widths[tier]].square().masked_fill(~active[..., None], 0).sum()
              for tier in TIERS}
    with reuse_decoder_geometry(model.semantic):
        for condition, generator in draws.items():
            variance = 0. if generator is None else 10**(-snr/10)/2
            received = z if generator is None else model.transmit(z, snr, generator=generator, chunks=chunks)
            trace, wire = [], {}
            model.receive(received, scales, q, xyz, snr, noise_variance=variance, graph=graph,
                          prefix_trace=trace, wire_details=wire)
            for tier in TIERS:
                key = (tier, *condition)
                # trace 中的档位、邻居和潜码均截至本层。q2 的语义解码也只能读到 q2 布局。
                latent, tiers = trace[tier-1][:2]
                pred = model.decode_received(latent, tiers, xyz, variance, graph=graph)
                valid = pred.flatten(0, 1).index_select(0, ids)
                buffers[key][offset:offset+len(ids)].copy_(to_raw(valid, scene.geometry, model))
                lo, hi = model.prefix_widths[tier-1:tier+1]
                wire_error = wire['restored'][..., lo:hi] - z[..., lo:hi]
                err = (latent-target).square().masked_fill(~active[..., None], 0).sum()
                sse = wire_error.square().masked_fill(~active[..., None], 0).sum()
                stats[key].append(torch.stack((err, energy[tier], sse)))
            del trace, wire, latent, pred, valid
    return len(ids)


@torch.no_grad()
def _decode(rt, scene, data, layouts, groups):
    model, cfg = rt.model, rt.settings
    count = sum(int((q > 0).sum()) for q in layouts)
    draws = {key: (torch.Generator(device=rt.device).manual_seed(key[2]) if key[0] == 'awgn' else None)
             for key in _conditions(cfg)}
    # 直接写入主机上的最终位置。渲染时逐份传回 GPU，避免额外整场拼接和多份点云常驻显存。
    buffers = {(t, *key): torch.empty(count, 59, dtype=data[0].dtype, device='cpu')
               for t in TIERS for key in draws}
    stats = {key: [] for key in buffers}
    actual, first, offset = [], 0, 0
    for batch, q, chunks in spatial_batches(data, layouts, groups):
        actual.append(len(chunks))
        offset += _decode_batch(model, scene, batch, q.to(rt.device), first, chunks, cfg.snr,
                                draws, buffers, stats, offset)
        first += len(q)
    if offset != count or not count:
        raise ValueError('恢复的点数与验证布局不一致')
    diagnostics = {}
    for key, parts in stats.items():
        tier = key[0]
        error, energy, wire = torch.stack(parts).double().sum(0).tolist()
        diagnostics[key] = dict(latent_mse=error/(count*model.cfg.latent_dim),
                                transmitted_power=energy/(count*model.layer_config.rates[tier]),
                                increment_wire_mse=wire/(count*model.segment_widths[tier-1]))
    return buffers, diagnostics, actual


def _start(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def _timing(device, start):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return dict(seconds=time.perf_counter()-start,
                peak_mib=torch.cuda.max_memory_allocated(device)/MIB if device.type == 'cuda' else 0.)


@torch.no_grad()
def profile_validation(rt):
    """用当前权重对照两档逐次独立解码，再按实测用时选择合批数。"""
    device, model, cfg = rt.device, rt.model, rt.settings
    identity = model.identity()
    with _validation(rt, 'truck') as (scene, data, layouts):
        n = min(len(data), 96)
        data, layouts = data[:n], layouts[:n]
        sizes = sorted({min(n, k) for k in (4, 8, 16, 24, 32, 48, 64, 96)} | {max(1, n//2)})
        model.spatial_eval_groups = sizes[0]
        _decode(rt, scene, data[:1], layouts[:1], 1)
        reference = {}
        start = _start(device)
        for tier in TIERS:
            tiers = [q.clamp_max(tier) for q in layouts]
            for path, trial, seed in _conditions(cfg):
                reference[tier, path, trial, seed] = decode_cached(
                    model, scene, data, tiers, cfg.snr, seed, noiseless=path == 'finite_noiseless')[0]
        baseline = dict(groups=sizes[0], **_timing(device, start))
        rows = []
        for groups in sizes:
            try:
                start = _start(device)
                raw, _, actual = _decode(rt, scene, data, layouts, groups)
                row = dict(groups=groups, merged_batches=actual, **_timing(device, start))
                available = ((torch.cuda.mem_get_info(device)[0]+torch.cuda.memory_reserved(device))/MIB
                             if device.type == 'cuda' else None)
                # 分档、分试次比较，避免固定的世界坐标稀释属性误差。
                errors = []
                for key, ref in reference.items():
                    diff = raw[key][:, 3:] - ref[:, 3:]
                    errors.append(float(diff.norm()/ref[:, 3:].norm().clamp_min(1.e-14)))
                del raw
                if not all(map(math.isfinite, errors)):
                    raise FloatingPointError('验证分批的属性误差非有限')
                room = available is None or row['peak_mib']+RESERVE_MIB < available
                row.update(available_mib=available, relative_l2=max(errors), valid=room and max(errors)<2.e-5)
                if not room:
                    row['reason'] = '显存余量不足'
            except torch.cuda.OutOfMemoryError:
                row = dict(groups=groups, valid=False, reason='CUDA OOM')
            rows.append(row)
            print('phase validation profile', row, flush=True)
            if 'reason' in row:
                gc.collect()
                torch.cuda.empty_cache()
                break
    if model.identity() != identity:
        raise RuntimeError('测速改变了权重')
    best = min((row for row in rows if row['valid']), key=lambda row: row['seconds'], default=None)
    selected = best['groups'] if best else None
    json_write(rt.out/'profile_phase.json', dict(codec_id=identity, scene='truck', batches=n,
               gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
               reserve_mib=RESERVE_MIB, independent=baseline, timings=rows, selected=selected))
    if selected is None:
        raise RuntimeError('前缀验证没有满足数值和显存要求的分批')
    return selected


@torch.no_grad()
def evaluate_phase(rt, name, groups):
    """逐视角计算源图、照片 PSNR，沿用联合训练存档的路径和试次顺序。"""
    with _validation(rt, name) as (scene, data, layouts):
        if not scene.val_cameras:
            raise ValueError('缺少联合阶段验证视角')
        start = _start(rt.device)
        raw, diagnostics, actual = _decode(rt, scene, data, layouts, groups)
        decoded = time.perf_counter()-start
        splits = window_splits.get()
        rows = []
        for key in diagnostics:
            tier, path, trial, seed = key
            quality = score(raw.pop(key), scene.val_cameras, scene, rt.device)
            rows.append(dict(layer=tier, path=path, trial=trial, seed=seed, diagnostics=diagnostics[key],
                             **quality))
        return dict(codec_id=rt.model.identity(), scope='validation',
                    views=[str(c.image_name) for c in scene.val_cameras], rows=rows,
                    groups=groups, merged_batches=actual, decode_seconds=decoded,
                    raster_splits=window_splits.get()-splits, **_timing(rt.device, start))
