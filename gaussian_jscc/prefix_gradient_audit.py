"""同一份 q1 权重下，配对检查保留点、梯度统计范围与发送端模拟前缀。"""
import argparse
from copy import copy
import gc
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from .decoder_crosscheck import publish, read


SCOPES = {
    'sender': ('attribute_context.0.sender.',),
    'receiver': ('attribute_context.0.receiver.',),
    'context': ('attribute_context.0.',),
    'core': ('encoders.0.', 'decoders.0.', 'wire_repair.layers.0.'),
    'all': ('',),
}


def compare(main, high, direct):
    """模拟前缀的贡献由两次同值前向的梯度相减得到。零梯度没有夹角。"""
    def cosine(a, b):
        scale = a.norm()*b.norm()
        return float(a.dot(b)/scale) if scale > 0 else None
    result = {}
    if main.keys() != high.keys() or main.keys() != direct.keys():
        raise ValueError('参数集合不一致')
    scopes = dict(SCOPES)
    if any(k.startswith('attribute_context.0.predictor.') for k in main):
        scopes['predictor'] = ('attribute_context.0.predictor.',)
    for name, prefixes in scopes.items():
        keys = [k for k in main if k.startswith(prefixes)]
        if not keys:
            raise ValueError(f'找不到参数组 {name}')
        a, b, d = [torch.cat([g[k].flatten() for k in keys]).double() for g in (main, high, direct)]
        s = b-d
        result[name] = dict(main=float(a.norm()), high=float(b.norm()), direct=float(d.norm()),
                            simulated=float(s.norm()), cosine=cosine(a, b), direct_cosine=cosine(a, d),
                            simulated_cosine=cosine(a, s), dot=float(a.dot(b)), direct_dot=float(a.dot(d)))
    return result


def layout_seed(row, phase, scenes, seed):
    index = scenes.index(row['scene'])
    turn, slot = divmod(row['phase_step']-1, len(scenes))
    if slot != index or row['source_step'] != phase['source_start'] + row['phase_step']:
        raise ValueError('训练记录和场景轮换不匹配')
    return seed + (turn+1+phase['visit_offset'])*1009 + index


def logged_rows(path, step, scenes):
    """读原训练日志或从中导出的视角清单。每个场景、每种信道条件选存档前最近一次删点。"""
    if path.suffix != '.jsonl':
        return read(path)
    latest = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row['step'] > step:
                break
            if (row.get('layer') == 1 and row.get('render_pass') == 2 and row.get('spatial_only')
                    and row.get('feedback')):
                latest[row['scene'],row['path']] = {k:row[k] for k in (
                    'scene','source_step','phase_step','path','views','tier_counts','step')}
    return [latest[name,condition] for condition in ('awgn','finite_noiseless') for name in scenes]


def backward(rt, scene, data, layouts, views, groups, row, upper, *, cut=False):
    from .cli import seed_all
    from .optimization import preserved_rng
    from .prefix_feedback import Visit, high_pass, primary_pass
    model = rt.model
    v = Visit('q1', 'mixed' if row['sparse'] else 1, row['path']=='finite_noiseless', 1, upper, row['index'])
    model.zero_grad(set_to_none=True)
    with preserved_rng(rt.device):
        seed_all(row['noise_seed'])
        if not upper:
            loss, stats = primary_pass(model, scene, data, layouts, views, groups, rt.settings,
                                       rt.scales, v, row['source_step'], rt.cal, {})
        else:
            # 仅改变发送端模拟前缀的求导开关。真实收包、修复掩码和增强层输入原样保留。
            encode = model.encode
            def transmit(*args, **kwargs):
                if not kwargs['track_prefix']:
                    raise ValueError('高档反馈路径未开启')
                kwargs['track_prefix'] = not cut
                return encode(*args, **kwargs)
            with patch.object(model, 'encode', transmit):
                loss, stats = high_pass(model, scene, data, layouts, views, groups, rt.settings, v)
        params = {k: (p.grad.detach().cpu() if p.grad is not None else torch.zeros_like(p, device='cpu'))
                  for k, p in model.named_parameters() if p.requires_grad}
        return params, float(loss), stats.get('peak_allocated_mib', 0.)


def profile(rt, scene, data, layouts, views, row):
    from .prefix_feedback_runtime import measure
    from .prefix_feedback import masked_inputs
    n = 12
    sample = copy(scene)
    sample.groups, sample.group_ids = scene.groups[:n], scene.group_ids[:n]
    sizes, timings = {}, {}
    for level in (1, 2, 3, 0):
        def execute(groups):
            if level == 0:
                encoded = masked_inputs(rt.model.semantic, data[:n], layouts[:n], groups)
                return torch.cat([x.flatten() for x in encoded]).cpu()
            gradients, loss, peak = backward(rt, sample, data[:n], layouts[:n], views, groups, row,
                                               0 if level == 1 else level)
            return torch.cat([torch.tensor([loss])] + [g.flatten() for g in gradients.values()]), peak
        execute(4)
        timings[level], sizes[level] = measure(rt, f'q{level}', [4, 6, 8, 12], execute, 1450)
    publish(rt.out/'profile.json', dict(sizes=sizes, timings=timings, gpu=torch.cuda.get_device_name(), batches=n))
    return sizes


def run(cfg):
    from .attribute_context_layout import scene_layout
    from .conditional_render import retained_source
    from .context_alternation import select_parameters
    from .prefix_feedback import masked_inputs
    from .prefix_feedback_runtime import Runtime, SCENES
    from .optimization import preserved_rng
    from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, state_digest
    from .progressive_attribute_evaluation import layout_for
    from .rendering import RenderReference
    cfg.out.mkdir(exist_ok=True, parents=True)
    rt = Runtime(cfg.base, cfg.manifest, cfg.out)
    ck = torch.load(cfg.frozen, weights_only=True, map_location='cpu')
    plan, progress = ck['plan'], ck['progress']
    phase = plan['schedule'][progress['phase_index']]
    base = rt.source['channel']
    if (phase.get('render_pass') != 2 or phase['stage'] != 1
            or plan['channel'] not in (base, dict(base, split_q1_prediction=True))
            or plan['scene_records'] != rt.source['scene_records']
            or plan['semantic_slot']['state_sha256'] != rt.source['semantic_slot']['state_sha256']):
        raise ValueError('需要同一语义底座、数据和双分支 G2 的 q1 第二段存档')
    for key, value in plan['settings'].items():
        if key not in ('semantic_checkpoint','manifest','digital_python') and value != rt.source['settings'].get(key):
            raise ValueError(f'训练设置不匹配 {key}')
    rt.cal, rt.scales = progress['wire_calibration'], ck['loss_scales']
    if plan['channel'] != base:
        with preserved_rng(rt.device):
            rt.model = LayeredAttributeCodec(rt.model.semantic, LayerConfig(**plan['channel'])).to(rt.device)
    rt.model.load_state_dict(ck['state'], strict=True)
    if state_digest(rt.model.semantic.state_dict()) != plan['semantic_slot']['state_sha256']:
        raise ValueError('语义权重已改变')
    names = list(SCENES[:3])
    rows = logged_rows(cfg.samples, progress['step'], names)
    meta = dict(step=progress['step'], sha256=hashlib.sha256(cfg.frozen.read_bytes()).hexdigest(),
                samples=rows, seed_rule='42 + 1000003 * logged step, paired across layouts and tiers',
                codec=rt.model.identity(), gpu=torch.cuda.get_device_name())
    publish(cfg.out/'plan.json', meta)
    sizes = None
    for row in rows:
        name = row['scene']
        scene, cache = rt.load(name)
        rt.model.set_scene_geometry(scene.geometry)
        select_parameters(rt.model, 'q1', 1)
        rt.model.train()
        lookup = {str(c.image_name):c for c in scene.cameras}
        views = [lookup[k] for k in row['views']]
        if len(views) != rt.settings.views_per_step or row['path'] not in ('awgn', 'finite_noiseless'):
            raise ValueError('训练视角数或信道路径不匹配')
        seed = layout_seed(row, phase, names, rt.settings.seed)
        kept = scene_layout(scene, 1, seed)
        counts = sum(torch.bincount(q[ids>=0], minlength=4)
                     for q, ids in zip(kept, scene.group_ids, strict=True))
        if counts.tolist() != row['tier_counts']:
            raise ValueError('删点布局与日志不匹配')
        full = layout_for(scene, 1, seed, layers=3)
        row = dict(row, index=names.index(name), noise_seed=rt.settings.seed+1000003*row['step'], sparse=False)
        batches = cache['resident_batches']
        if sizes is None:
            sizes = profile(rt, scene, batches, full, views, row)
        for sparse in (False, True):
            start = time.perf_counter()
            row['sparse'] = sparse
            current, data, layouts = scene, batches, full
            if sparse:
                current, layouts = copy(scene), kept
                current.reference = RenderReference(retained_source(scene, kept, 'cpu'), scene.degree,
                                                    scene.white_background)
                data = masked_inputs(rt.model.semantic, batches, layouts, sizes[0])
            rt.host.headroom('gradient', scenes=[scene])
            def compute(upper, cut=False):
                key = upper or 1
                while True:
                    try:
                        return backward(rt, current, data, layouts, views, sizes[key], row, upper, cut=cut)
                    except torch.cuda.OutOfMemoryError:
                        if sizes[key] == 1:
                            raise
                    rt.model.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    sizes[key] //= 2
                    print('CUDA OOM，按原随机序列减少合批', sizes, flush=True)
            main, loss, peak = compute(0)
            results = {}
            for upper in (2, 3):
                high, value, p = compute(upper)
                direct, replay, d = compute(upper, True)
                if abs(value-replay) > 1e-7:
                    raise ValueError(f'截断梯度改变了前向结果 {value} {replay}')
                scopes = compare(main, high, direct)
                results[upper] = dict(loss=value, replay_error=abs(value-replay), scopes=scopes)
                peak = max(peak, p, d)
                print(name, row['path'], 'sparse', sparse, 'q', upper,
                      {k:round(v['cosine'], 4) if v['cosine'] is not None else None
                       for k, v in scopes.items()}, flush=True)
            publish(cfg.out/f"{row['step']}_{int(sparse)}.json",
                    dict(row=row, layout_seed=seed, main=loss, higher=results, peak_mib=peak, groups=sizes,
                         seconds=time.perf_counter()-start))
            del data, current
    if rt.model.identity() != meta['codec']:
        raise ValueError('回放期间模型状态改变')
    publish(cfg.out/'complete.json', dict(rows=len(rows)*2, codec=meta['codec']))


if __name__ == '__main__':
    from .cli import seed_all
    from .stable_raster import stable_rasterization
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'manifest', 'out', 'frozen', 'samples'):
        parser.add_argument('--'+arg, type=Path, required=True)
    seed_all(42)
    with stable_rasterization():
        run(parser.parse_args())
