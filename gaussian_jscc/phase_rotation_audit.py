"""从第 1500 步的完整 Adam 状态回放五个轮换窗口，在相同位置评估 q2、q3。"""
from argparse import ArgumentParser
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
from statistics import fmean
import time

import torch

from .cli import seed_all
from .conditional_delivery_experiment import (VERSION, checkpoint, clip_separately, make_optimizer,
                                               plan_for, profile, training_step, upgrade, verify_noise)
from .decoder_crosscheck import paired_rows, publish, read
from .optimization import preserved_rng
from .prefix_feedback_experiment import retry_smaller
from .prefix_feedback_runtime import Runtime, SCENES
from .stable_raster import stable_rasterization, window_splits


STARTS = tuple(range(1500, 1800, 72))
TRANSITIONS = ('q2_awgn', 'q3_awgn', 'mixed_awgn', 'mixed_finite')
NODES = tuple(s + i for s in STARTS for i in range(0, 13, 3))
METRICS = ('source_psnr', 'photo_psnr')


def audit_schedule(visits, ids, scenes, settings):
    expected = ((1, False), (2, False), (3, False), ('mixed', False), ('mixed', True))
    for start in STARTS:
        for i, (tier, finite) in enumerate(expected):
            end = start+3*i
            actual = [(v.layout, v.finite, v.scene) for v in visits[end-3:end]]
            if actual != [(tier, finite, j) for j in range(3)]:
                raise ValueError(f'第 {end} 步所处的轮换位置改变')
    records = []
    for step in range(NODES[0]+1, NODES[-1]+1):
        v = visits[step-1]
        scene = scenes[SCENES[v.scene]]
        records.append(dict(step=step, visit=asdict(v), scene=scene.name,
                            views=[str(scene.cameras[i].image_name) for i in ids[step-1]],
                            noise_seed=settings.seed+1000003*step, layout_seed=settings.seed+1009*step))
    return records, hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def validation_means(doc, reference, step):
    """两个端点核验存档。跨卡累积的终点差异单独保留，不混入窗口内差值。"""
    archived = dict(reference, rows=[r for r in reference['rows'] if r['layer'] in (2, 3)])
    pairs = paired_rows(doc, archived)
    if len(pairs) != 10:
        raise ValueError('验收需要两档各一次无噪声和四次带噪声')
    if step == NODES[0] and doc['codec_id'] != archived['codec_id']:
        raise ValueError('起点权重发生改变')
    if step == NODES[0]:
        peak = max(abs(x-y) for a, b in pairs for r, s in zip(
            a['per_view_source_photo'], b['per_view_source_photo'], strict=True)
            for x, y in zip(r, s, strict=True))
        if peak > .002:
            raise ValueError(f'起点评估不匹配，逐视角最大差 {peak}')
    means = {}
    for tier in (2, 3):
        for path in ('finite_noiseless', 'awgn'):
            selected = [a for a, _ in pairs if a['layer'] == tier and a['path'] == path]
            if len(selected) != (4 if path == 'awgn' else 1):
                raise ValueError('配对验证缺少试次')
            for metric in METRICS:
                means[f'q{tier}_{path}_{metric}'] = fmean(r[metric] for r in selected)
    return means


def summarize(series):
    """汇总相邻的三步变化，另外四段各 60 步的变化也计入总差。"""
    report = {}
    for metric in series[NODES[0]]:
        values = {k: v[metric] for k, v in series.items()}
        deltas = {key: [values[s+3*i+3]-values[s+3*i] for s in STARTS if s+3*i+3 in values]
                  for i, key in enumerate(TRANSITIONS)}
        deltas['between_windows_60_steps'] = [
            values[s]-values[s-60] for s in STARTS[1:] if s in values]
        total = values[max(values)] - values[NODES[0]]
        if abs(sum(sum(row) for row in deltas.values()) - total) > 1e-8:
            raise ValueError('分段画质变化与起止差值不一致')
        report[metric] = dict(levels=values, net=total, deltas=deltas,
                              mean_delta={key: fmean(v) for key, v in deltas.items() if v})
    return report


def archive(run, step, name):
    return read(run/'evaluation'/f'step_{step:06d}'/name/'summary.json')


@torch.no_grad()
def monitor(rt, run, step, sizes):
    from .phase_prefix_validation import evaluate_phase
    rt.model.zero_grad(set_to_none=True)
    rt.model.eval()
    rt.model.active_stage = None
    identity = rt.model.identity()
    current = {}
    for name in SCENES[:3]:
        rt.host.headroom('phase_validation', step, rt.scenes.values())
        path = rt.out/'evaluation'/f'step_{step:06d}'/name/'summary.json'
        exists = path.exists()
        doc = read(path) if exists else retry_smaller(
            rt, sizes, ['phase'], lambda: evaluate_phase(rt, name, sizes['phase']))
        if doc['codec_id'] != identity:
            raise ValueError('已有验证记录与本步权重不匹配')
        current[name] = validation_means(doc, archive(run, 1500, name), step)
        if not exists:
            publish(path, doc)
    if rt.model.identity() != identity:
        raise RuntimeError('验证改变训练权重')
    print('validated', step, 'q2/q3 source', *[
        round(fmean(v[f'q{k}_awgn_source_psnr'] for v in current.values()), 4) for k in (2, 3)], flush=True)
    publish(rt.out/'windows'/f'{step}.json', current)
    history = {s: read(rt.out/'windows'/f'{s}.json') for s in NODES if s <= step}
    summary = {name: summarize({s: m[name] for s, m in history.items()}) for name in current}
    all_scenes = {s: {k: fmean(v[k] for v in m.values()) for k in current[SCENES[0]]}
                  for s, m in history.items()}
    summary['three_scene_mean'] = summarize(all_scenes)
    if step == NODES[-1]:
        drift = {}
        for name in current:
            final = archive(run, step, name)
            ref = validation_means(dict(final, rows=[r for r in final['rows'] if r['layer'] in (2, 3)]),
                                   archive(run, 1500, name), step)
            drift[name] = {k: current[name][k]-ref[k] for k in ref}
        summary['replay_minus_archived_1800'] = drift
    publish(rt.out/'summary.json', summary)


def run(cfg):
    from .phase_prefix_validation import profile_validation
    if cfg.out.resolve() in (cfg.run.resolve(), cfg.base.resolve()):
        raise ValueError('回放需要独立目录')
    cfg.out.mkdir(exist_ok=True, parents=True)
    rt = Runtime(cfg.base, cfg.manifest, cfg.out)
    rt.model = upgrade(rt.model)
    for name in SCENES[:3]:
        rt.load(name)
    original = read(cfg.run/'plan.json')
    plan, visits, ids = plan_for(rt, original['reference_rotation_sha256'])
    plan['reference_noise_sha256'] = verify_noise(rt.device)
    if json.loads(json.dumps(plan)) != original:
        raise ValueError('重建训练计划与原实验不匹配')
    records, digest = audit_schedule(visits, ids, rt.scenes, rt.settings)
    if digest != cfg.reference_updates:
        raise ValueError('相机、档位、布局或噪声与实际训练记录不一致')
    provenance = dict(start=NODES[0], end=NODES[-1], updates_sha256=digest, nodes=list(NODES),
                      device=torch.cuda.get_device_name(), source_sha256=rt.hash,
                      initial_codec_id=archive(cfg.run, NODES[0], 'truck')['codec_id'])
    if (rt.out/'audit.json').exists() and read(rt.out/'audit.json') != provenance:
        raise ValueError('已有阶段回放与当前任务不匹配')
    publish(rt.out/'audit.json', provenance)
    publish(rt.out/'plan.json', plan)
    folder = rt.out/'checkpoints'
    folder.mkdir(exist_ok=True)
    latest = folder/'latest.pt'
    p = latest if latest.exists() else cfg.run/'checkpoints/step_001500.pt'
    saved = torch.load(p, map_location='cpu', weights_only=True)
    start = saved['progress']['step']
    if (saved['family'] != VERSION or json.loads(json.dumps(saved['plan'])) != original
            or not NODES[0] <= start <= NODES[-1] or (p != latest and start != NODES[0])):
        raise ValueError('续测存档与源实验不一致')
    rt.model.load_state_dict(saved['state'], strict=True)
    opt = make_optimizer(rt.model, rt.settings.render_lr)
    opt.load_state_dict(saved['optimizer'])
    del saved
    if not opt.state or (start == NODES[0] and rt.model.identity() != provenance['initial_codec_id']):
        raise ValueError('缺少 Adam 状态或起点权重不一致')
    log = rt.out/'updates'
    with preserved_rng(rt.device):
        sizes = profile(rt, training_only=True)
        rt.model.zero_grad(set_to_none=True)
        rt.model.eval()
        rt.model.active_stage = None
        sizes['phase'] = profile_validation(rt)
    gc.collect()
    torch.cuda.empty_cache()
    print('profile complete', sizes, flush=True)
    if start in NODES:
        with preserved_rng(rt.device):
            monitor(rt, cfg.run, start, sizes)
    for step in range(start+1, NODES[-1]+1):
        meta = records[step-NODES[0]-1]
        name, visit = meta['scene'], visits[step-1]
        scene, cache = rt.load(name)
        cameras = [scene.cameras[i] for i in ids[step-1]]
        keys = ['mixed', 'clean'] if visit.layout == 'mixed' else [f'q{visit.cap}']
        rt.host.headroom('phase_train', step, rt.scenes.values())
        t0, splits = time.perf_counter(), window_splits.get()
        loss, stats = retry_smaller(rt, sizes, keys,
            lambda: training_step(rt, scene, cache, cameras, visit, step, sizes))
        norm, coverage = clip_separately(rt.model, rt.limit)
        opt.step()
        torch.cuda.synchronize()
        seconds = time.perf_counter()-t0
        publish(log/f'{step}.json', dict(**meta, main_loss=loss, grad_norm=norm, coverage_grad_norm=coverage,
                clipped=norm > rt.limit, coverage_clipped=coverage > rt.limit, groups={k:sizes[k] for k in keys},
                raster_splits=window_splits.get()-splits, seconds=seconds, **stats))
        print(step, name, visit.layout, 'loss', loss, 'grad', norm, 'peak MiB',
              round(stats['peak_allocated_mib']), 'seconds', round(seconds, 2), flush=True)
        if step in NODES or step % 15 == 0:
            checkpoint(rt, plan, step, opt)
        if step in NODES:
            with preserved_rng(rt.device):
                monitor(rt, cfg.run, step, sizes)
    publish(rt.out/'complete.json', dict(step=NODES[-1], codec_id=rt.model.identity(), nodes=len(NODES)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('base', 'manifest', 'run', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--reference-updates', required=True)
    torch.set_num_threads(4)
    seed_all(42)
    with stable_rasterization():
        run(parser.parse_args())
