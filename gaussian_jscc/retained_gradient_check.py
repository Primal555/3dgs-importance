"""固定已完成的 G2 信道，分开检查混档、删点和渲染参照对梯度的影响。"""
from argparse import ArgumentParser
from copy import copy
import json
from pathlib import Path
import time

import torch

from .attribute_context_layout import scene_layout
from .cli import seed_all
from .conditional_render import KeptReference, retained_source
from .context_alternation import select_parameters
from .modular_experiment import json_write
from .optimization import preserved_rng
from .prefix_feedback import Visit, masked_inputs, primary_pass
from .prefix_feedback_experiment import retry_smaller
from .prefix_feedback_runtime import Runtime, SCENES
from .progressive_attribute_evaluation import layout_for
from .stable_raster import stable_rasterization


def last_visits(log):
    rows = {}
    with log.open(encoding='utf8') as fp:
        for line in fp:
            row = json.loads(line)
            if (row['phase'] == 'render' and row['path'] == 'awgn'
                    and row['layout'] != 'uniform' and row['layer'] in (1, 3)):
                rows[row['scene'], row['layer']] = row
    return rows


def comparison(reference, candidate):
    def compare(a, b):
        x, y = a.double(), b.double()
        return dict(cosine=float(torch.nn.functional.cosine_similarity(x, y, dim=0)),
                    norm=float(y.norm()), change_norm=float((x-y).norm()))
    return {key: compare(v, candidate[key]) for key, v in reference.items()}


def check(rt, scene, cache, row, sizes):
    model, settings = rt.model, rt.settings
    tier = row['layer']
    idx = SCENES.index(scene.name)
    step = row['step']
    lookup = {str(c.image_name): c for c in scene.cameras}
    cameras = [lookup[k] for k in row['views']]
    if len(cameras) != settings.views_per_step:
        raise ValueError('训练视角数不一致')
    seed = settings.seed + 1009*((row['phase_step']-1)//3+1) + idx
    original = layout_for(scene, tier, seed, layers=3)
    masked = scene_layout(scene, tier, seed)
    restored = scene_layout(scene, tier, seed, retain_all=True)
    for q, r, u in zip(masked, restored, original, strict=True):
        if not torch.equal(q[q>0], r[q>0]) or not torch.equal(r>0, u>0):
            raise ValueError('保留的高斯或档位不一致')
    counts = sum(torch.bincount(q[ids>=0], minlength=4)
                 for q, ids in zip(masked, scene.group_ids, strict=True))
    if counts.tolist() != row['tier_counts']:
        raise ValueError('与原训练布局不一致')
    key = f'q{tier}'
    model.set_scene_geometry(scene.geometry)
    rt.teacher.set_scene_geometry(scene.geometry)
    select_parameters(model, key, tier)
    model.train()
    head = model.semantic.semantic_decoder.branches['geometry'].heads['opacity']
    # 只读探针，观察冻结的语义不透明度头若解冻会收到的信号。全程无优化器更新。
    head.requires_grad_(True)
    data = cache['resident_batches']
    subset = masked_inputs(rt.teacher, data, masked, sizes['mask'])
    kept = copy(scene)
    kept.reference = KeptReference(retained_source(scene, masked, rt.device), scene)
    result = dict(step=step, layout_seed=seed, views=row['views'], counts=counts.tolist(),
                  noise_seed=settings.seed+1000003*step, cases={})
    cases = [('uniform', scene, data, original)]
    if tier == 3:
        cases.append(('tiers_only', scene, data, restored))
    cases.extend([('deleted_full', scene, subset, masked), ('deleted_kept', kept, subset, masked)])
    grads = {}
    for name, target, inputs, layout in cases:
        v = Visit(key, tier if name == 'uniform' else 'mixed', False, tier, 0, idx)
        def backward():
            seed_all(result['noise_seed'])
            model.zero_grad(set_to_none=True)
            return primary_pass(model, target, inputs, layout, cameras, sizes[key], settings, rt.scales,
                                v, step, rt.cal, cache)
        t0 = time.perf_counter()
        loss, stats = retry_smaller(rt, sizes, [key], backward)
        grads[name] = dict(
            channel=torch.cat([p.grad.flatten() for k, p in model.named_parameters()
                               if not k.startswith('semantic.') and p.grad is not None]).cpu(),
            opacity=torch.cat([p.grad.flatten() for p in head.parameters()]).cpu())
        metrics = dict(loss=float(loss), aux=stats['aux_loss'], render=stats['render_loss'],
                       groups=sizes[key], peak_mib=stats['peak_allocated_mib'],
                       seconds=time.perf_counter()-t0, vs_uniform=comparison(grads['uniform'], grads[name]))
        result['cases'][name] = metrics
        print(scene.name, tier, name, 'cos', *(round(v['cosine'], 4)
              for v in metrics['vs_uniform'].values()), 'sec', round(metrics['seconds'], 2), flush=True)
    if abs(result['cases']['deleted_full']['aux'] - result['cases']['deleted_kept']['aux']) > 1e-6:
        raise ValueError('替换参照时辅助损失发生变化')
    result['reference_change'] = comparison(grads['deleted_kept'], grads['deleted_full'])
    model.zero_grad(set_to_none=True)
    return result


def main():
    parser = ArgumentParser()
    for name in ('base', 'manifest', 'log', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--groups', type=int, required=True)
    cfg = parser.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    seed_all(42)
    rows = last_visits(cfg.log)
    sizes = dict(q1=cfg.groups, q3=cfg.groups, mask=cfg.groups)
    with stable_rasterization():
        rt = Runtime(cfg.base, cfg.manifest, cfg.out)
        initial = rt.model.identity()
        with preserved_rng(rt.device):
            for name in SCENES[:3]:
                scene, cache = rt.load(name)
                for tier in (1, 3):
                    rt.host.headroom('gradient_check', scenes=[scene])
                    record = check(rt, scene, cache, rows[name, tier], sizes)
                    json_write(cfg.out/f'{name}_q{tier}.json', dict(source=rt.hash, **record))
                del rt.scenes[name], rt.caches[name], scene, cache
        if rt.model.identity() != initial:
            raise RuntimeError('检查改变了底座权重')
        json_write(cfg.out/'complete.json', dict(model=initial, sizes=sizes))


if __name__ == '__main__':
    main()
