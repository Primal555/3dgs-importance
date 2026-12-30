"""交叉回放联合训练的两个存档。每种信道只解码一次，四种接收端组合共享该收包。"""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
import gc
import json
import math
from pathlib import Path
from statistics import fmean
import time

import torch

from .cli import seed_all
from .conditional_delivery_experiment import VERSION, upgrade, verify_noise
from .data import to_raw
from .decoder_crosscheck import paired_rows, publish, read
from .prefix_feedback_experiment import retry_smaller, score
from .prefix_feedback_runtime import Runtime, SCENES, measure, MIB
from .progressive_attribute_channel import evaluation_batches, state_digest
from .progressive_attribute_evaluation import layout_for
from .semantic_attribute_codec import reuse_decoder_geometry
from .stable_raster import stable_rasterization


STEPS = (1500, 1800)
FACTORS = ('channel', 'geometry_head', 'decoder_rest')
HEAD = ('branches.geometry.condition.1', 'branches.geometry.readout.1.weight',
        'branches.geometry.readout.1.bias')
METRICS = ('source_psnr', 'photo_psnr')


def decoder_grid(models):
    """第一位指定 q2/q3 共用的几何条件和读出，第二位指定其余解码参数。"""
    grid = {}
    for head, rest in product(range(2), repeat=2):
        source = models[head].delivery_decoder
        decoder = models[rest].delivery_decoder
        if source.branches['geometry'].levels != 2 or decoder.branches['geometry'].levels != 2:
            raise ValueError('此归因针对几何条件及读出由 q2/q3 共用的模型')
        if head != rest:
            decoder = deepcopy(decoder)
            state = decoder.state_dict()
            other = source.state_dict()
            for name in HEAD:
                state[name] = other[name]
            decoder.load_state_dict(state, strict=True)
        grid[f'{head}{rest}'] = decoder
    return grid


def attribution(values):
    """对六种替换顺序取平均，保留完整组合，便于检查交互影响。"""
    result = {}
    for j, name in enumerate(FACTORS):
        effects = []
        for key in values:
            if key[j] == '0':
                high = key[:j]+'1'+key[j+1:]
                effects.append((values[high]-values[key]) / (3*math.comb(2, key.count('1'))))
        result[name] = sum(effects)
    if len(values) != 8 or abs(sum(result.values())-(values['111']-values['000'])) > 1e-8:
        raise ValueError('交叉组合不完整')
    return result


def load_endpoints(rt, run):
    models = []
    for step in STEPS:
        ck = torch.load(run/'checkpoints'/f'step_{step:06d}.pt', map_location='cpu', weights_only=True)
        p = ck['plan']
        if (p['version'] != VERSION or ck['family'] != VERSION or ck['progress']['step'] != step
                or p['source_sha256'] != rt.hash or json.loads(json.dumps(p)) != read(run/'plan.json')
                or p['reference_noise_sha256'] != verify_noise(rt.device)):
            raise ValueError('权重、底座、噪声或轮换记录不一致')
        model = upgrade(deepcopy(rt.model))
        if model.layer_config.to_dict() != p['channel']:
            raise ValueError('信道配置不一致')
        model.load_state_dict(ck['state'], strict=True)
        if state_digest(model.semantic.state_dict()) != p['semantic_slot']['state_sha256']:
            raise ValueError('纯语义权重发生改变')
        models.append(model)
    old, new = [m.state_dict() for m in models]
    for k in old:
        if not k.startswith(('encoders.', 'decoders.', 'wire_repair.', 'attribute_context.',
                             'delivery_decoder.')) and not torch.equal(old[k], new[k]):
            raise ValueError(f'未纳入比较的参数发生变化 {k}')
    return models


@torch.no_grad()
def decode_grid(models, grid, scene, data, layouts, snr, seed, finite, groups):
    """按原始块序生成噪声，只在当前合批中保存恢复的 latent 和邻居。"""
    device = models[0].attr_mean.device
    result = {}
    for i, model in enumerate(models):
        model.eval().set_scene_geometry(scene.geometry)
        model.spatial_eval_groups = groups
        generator = torch.Generator(device=device).manual_seed(seed)
        buffer = {suffix: [] for suffix in grid}
        for batch, q, first, _, chunks in evaluation_batches(model, data, layouts):
            batch, q = batch.to(device), q.to(device)
            received = []
            with reuse_decoder_geometry(model.semantic):
                with model.delivery_decoder.register_forward_pre_hook(lambda module, args: received.append(args)):
                    normal = model.forward_cached(batch[..., :59], batch[..., 59:59+model.cfg.latent_dim],
                        q, snr, noiseless=finite, generator=generator, first_block=first, eval_chunks=chunks)[0]
                args, = received
                for suffix, decoder in grid.items():
                    pred = normal if decoder is model.delivery_decoder else decoder(*args)
                    buffer[suffix].append(to_raw(pred[q > 0], scene.geometry, model).cpu())
            del pred, args, received, normal
        for suffix, pieces in buffer.items():
            result[str(i)+suffix] = torch.cat(pieces)
    return result


def profile(rt, models, grid, scene, data, tier):
    layouts = layout_for(scene, tier, 42, layers=3)
    n = min(len(data), 64)
    def run(groups):
        values = decode_grid(models, grid, scene, data[:n], layouts[:n], rt.settings.snr, 1042, False, groups)
        return torch.cat([x[::16] for x in values.values()])
    run(8)
    rows, selected = measure(rt, f'eval{tier}', [8, 16, 24, 32, 48, 64], run, reserve=1250)
    publish(rt.out/f'profile_q{tier}.json', dict(batches=n, gpu=torch.cuda.get_device_name(),
                                                selected=selected, timings=rows))
    return selected


def replay(rt, models, grid, scene, data, tier, refs, sizes):
    ref, end = refs
    key = f'eval{tier}'
    layouts = layout_for(scene, tier, rt.settings.seed+700001, layers=3)
    path, trial = ref['path'], ref['trial']
    start = time.perf_counter()
    def evaluate():
        torch.cuda.reset_peak_memory_stats()
        raw = decode_grid(models, grid, scene, data, layouts, rt.settings.snr, ref['seed'],
                          path == 'finite_noiseless', sizes[key])
        values = {k: score(x, scene.val_cameras, scene, rt.device) for k, x in raw.items()}
        return values, torch.cuda.max_memory_allocated()/MIB
    values, peak = retry_smaller(rt, sizes, [key], evaluate)
    errors = {k: max(abs(values[k][m]-r[m]) for m in METRICS)
              for k, r in [('000', ref), ('111', end)]}
    view_errors = {
        k: max(abs(x-y) for actual, saved in zip(values[k]['per_view_source_photo'],
                                                  r['per_view_source_photo'], strict=True)
               for x, y in zip(actual, saved, strict=True))
        for k, r in [('000', ref), ('111', end)]}
    if max(errors.values()) > .001 or max(view_errors.values()) > .002:
        raise ValueError(f'端点重放偏差异常，均值 {errors}，逐视角最大差 {view_errors}')
    changes = {metric: attribution({k:v[metric] for k,v in values.items()}) for metric in METRICS}
    return dict(scene=scene.name, tier=tier, path=path, trial=trial, seed=ref['seed'], values=values,
                reference_error=errors, max_view_error=view_errors, attribution=changes, groups=sizes[key], peak_mib=peak,
                seconds=time.perf_counter()-start)


def summarize(trials):
    return {metric: {
        'values': {k: fmean(t['values'][k][metric] for t in trials) for k in trials[0]['values']},
        'attribution': {k: fmean(t['attribution'][metric][k] for t in trials) for k in FACTORS}}
        for metric in METRICS}


@torch.no_grad()
def run(cfg):
    cfg.out.mkdir(exist_ok=True, parents=True)
    rt = Runtime(cfg.base, cfg.manifest, cfg.out)
    models = load_endpoints(rt, cfg.run)
    grid = decoder_grid(models)
    ids = [m.identity() for m in models]
    plan = dict(steps=list(STEPS), model_ids=ids, factors=list(FACTORS), head=list(HEAD), base=rt.hash,
                scope='validation', snr=rt.settings.snr, trials=rt.settings.trials,
                delivery='same fixed XYZ16 and scale convention as the archived paired run')
    if (cfg.out/'plan.json').exists() and read(cfg.out/'plan.json') != plan:
        raise ValueError('续测模型已改变')
    publish(cfg.out/'plan.json', plan)
    results, sizes = {}, {}
    for name in SCENES[:3]:
        scene, cache = rt.load(name)
        docs = [read(cfg.run/'evaluation'/f'step_{step:06d}'/name/'summary.json') for step in STEPS]
        if ([d['codec_id'] for d in docs] != ids or
                docs[0]['views'] != [str(c.image_name) for c in scene.val_cameras]):
            raise ValueError(f'{name} 存档或验证视角不一致')
        refs = paired_rows(*docs)
        data = [x[..., :59+rt.model.cfg.latent_dim] for x in cache['resident_batches']]
        for tier in (2, 3):
            key = f'eval{tier}'
            if key not in sizes:
                sizes[key] = profile(rt, models, grid, scene, data, tier)
            for path in ('finite_noiseless', 'awgn'):
                batch = []
                selected = [r for r in refs if r[0]['layer']==tier and r[0]['path']==path]
                count = rt.settings.trials if path == 'awgn' else 1
                if sorted((r['trial'], r['seed']) for r, _ in selected) != [
                        (i, rt.settings.seed+1000+i) for i in range(count)]:
                    raise ValueError('噪声试次或种子不一致')
                for pair in selected:
                    rt.host.headroom('cross', scenes=[scene])
                    target = cfg.out/name/f"q{tier}_{path}_{pair[0]['trial']}.json"
                    if not target.exists():
                        publish(target, replay(rt, models, grid, scene, data, tier, pair, sizes))
                    item = read(target)
                    if ((item['scene'], item['tier'], item['path'], item['trial'], item['seed']) !=
                            (name, tier, path, pair[0]['trial'], pair[0]['seed'])
                            or max(item['max_view_error'].values()) > .002
                            or max(item['reference_error'].values()) > .001):
                        raise ValueError(f'已有回放记录不匹配 {target}')
                    batch.append(item)
                    print(name, tier, path, item['trial'], 'seconds', round(item['seconds'], 2),
                          'peak', round(item['peak_mib']), 'source', item['attribution']['source_psnr'], flush=True)
                results[f'{name}_q{tier}_{path}'] = summarize(batch)
                publish(cfg.out/'summary.json', results)
        rt.host.release([scene])
        del rt.scenes[name], rt.caches[name], data, scene, cache
        gc.collect()
        torch.cuda.empty_cache()
    if ids != [m.identity() for m in models]:
        raise RuntimeError('回放改变了存档权重')
    publish(cfg.out/'complete.json', dict(model_ids=ids, reports=len(results)))


if __name__ == '__main__':
    parser = ArgumentParser()
    for key in ('base', 'manifest', 'run', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    torch.set_num_threads(4)
    seed_all(42)
    with stable_rasterization():
        run(parser.parse_args())
