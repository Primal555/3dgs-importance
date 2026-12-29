"""对同一批真实高斯执行前向、重放反传和验证，按吞吐选择每档执行分片。"""
from copy import copy
import gc
import json
from statistics import median
import time

import torch

from .optimization import preserved_rng
from .progressive_attribute_channel import configure_stage
from .progressive_attribute_evaluation import decode_cached


MIB = 2**20


def resident_data(caches, device):
    for cache in caches.values():
        sizes = [len(t) for t in cache['training_batches']]
        batches = cache['training_batches']
        width = max(t.size(1) for t in batches)
        tensor = torch.cat([torch.nn.functional.pad(t, (0, 0, 0, width-t.size(1))) for t in batches]).to(device)
        cache['resident'] = tensor
        cache['resident_batches'] = [x[:, :t.size(1)] for t, x in zip(batches, tensor.split(sizes))]


def prepare_runtime(model, scenes, caches, scales, args, out, run=None):
    device = next(model.parameters()).device
    # 固定语义缓存按原始块索引访问。混档仍然重新计算删点后的语义输出。
    mib = sum(t.numel()*t.element_size() for c in caches.values() for t in c['training_batches'])/MIB
    if mib < .25*torch.cuda.mem_get_info(device)[0]/MIB:
        resident_data(caches, device)
        print(f'三场景冻结特征常驻显存 {mib:.0f} MiB', flush=True)
    if run is None:
        return
    report = dict(gpu=torch.cuda.get_device_name(device), profile_only=True,
                  torch=str(torch.__version__), tiers={}, scene=scenes[0].name)
    scene = copy(scenes[0])
    views = scene.cameras[:args.views_per_step]
    cache = caches[scene.name]
    data = cache['batches'][:128]
    # 每次对同一组真实块和原相机执行完整渲染、方向探针及反向。计时结果不作画质评估。
    n = min(16, len(scene.groups))
    scene.groups, scene.group_ids = scene.groups[:n], scene.group_ids[:n]
    train = {k: (v[:n] if k in ('training_batches', 'resident_batches') else v) for k, v in cache.items()}
    model.wire_weight, model.surface_weight = .1, .1
    args = copy(args)
    for tier in (1, 2, 3):
        row = report['tiers'][str(tier)] = {}
        configure_stage(model, tier, 1.e-4)
        layouts = [(ids >= 0).long()*tier for ids in scenes[0].group_ids[:len(data)]]

        def execute(kind, size):
            model.zero_grad(set_to_none=True)
            with preserved_rng(device):
                if kind == 'eval':
                    model.spatial_eval_groups = size
                    points, _ = decode_cached(model, scene, data, layouts, args.snr, args.seed)
                    return points
                args.spatial_render_groups = size
                local = train
                if kind == 'bootstrap' and size == 0:
                    local = dict(train, resident=None)
                loss, stats = run(model, scene, local, dict(stage=tier, phase=kind), 2, views,
                                  scales, args, 0, global_step=3)
                gradients = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
                if not torch.isfinite(gradients).all() or abs(stats['directional']['ratio']-.2) > 1.e-4:
                    raise RuntimeError('测速时梯度异常')
                return torch.cat((loss.reshape(1), gradients)).cpu()

        for kind, sizes in [('bootstrap', [0, 1]), ('render', [4, 8, 12, 16]), ('eval', [16, 32, 64, 128])]:
            rows = row[kind] = []
            reference = None
            if kind == 'bootstrap':
                execute(kind, 0)
                execute(kind, 1)
            for size in sizes:
                try:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    times = []
                    for _ in range(5 if kind == 'bootstrap' else 1):
                        start = time.perf_counter()
                        vector = execute(kind, size)
                        torch.cuda.synchronize(device)
                        times.append(time.perf_counter()-start)
                    peak = torch.cuda.max_memory_allocated(device)/MIB
                    if reference is None:
                        reference = vector
                    error = float((reference-vector).norm()/reference.norm().clamp_min(1.e-15))
                    if not torch.isfinite(vector).all():
                        raise FloatingPointError('非有限测速结果')
                    free = (torch.cuda.mem_get_info(device)[0]+torch.cuda.memory_reserved(device))/MIB
                    valid = error < (2.e-3 if kind == 'render' else 2.e-5) and peak+2048 < free
                    record = dict(size=size, seconds=median(times), peak_mib=round(peak, 1),
                                  relative_l2=error, valid=valid, input_batches=dict(
                                      bootstrap=1, render=n, eval=len(data))[kind])
                except torch.cuda.OutOfMemoryError:
                    record = dict(size=size, valid=False, reason='CUDA OOM')
                rows.append(record)
                print('profile', tier, kind, record, flush=True)
                if 'reason' in record:
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    break
            eligible = [r for r in rows if r['valid']]
            if not eligible:
                raise RuntimeError(f'q{tier} {kind} 没有通过显存和数值核对的配置')
            row[kind+'_groups'] = min(eligible, key=lambda x: x['seconds'])['size']
            report_path = out/'profile.json'
            report_path.write_text(json.dumps(report, indent=2), encoding='utf8')
    model.zero_grad(set_to_none=True)
    return report
