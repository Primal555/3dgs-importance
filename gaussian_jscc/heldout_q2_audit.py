"""交叉组合两次联合训练的 q2 信道和条件语义解码器，重放留出场景与同场景不同点云。"""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
from statistics import fmean
import time

import torch

from .decoder_crosscheck import CHANNEL, publish, read


METRICS = ('source_psnr', 'photo_psnr')


def effects(values):
    """分别列出固定另一端时的变化，并对两种替换顺序等权平均。"""
    a, b, c, d = (values[k] for k in ('00', '01', '10', '11'))
    return dict(total=d-a, channel=((c-a)+(d-b))/2, decoder=((b-a)+(d-c))/2,
                interaction=(d-c)-(b-a))


def endpoints(rt, runs):
    from .conditional_delivery_experiment import VERSION, upgrade, verify_noise
    from .progressive_attribute_channel import state_digest
    models, plans = [], []
    for i, folder in enumerate(runs):
        ck = torch.load(folder/'checkpoints/step_001800.pt', map_location='cpu', weights_only=True)
        p = ck['plan']
        if (p['version'] != VERSION or ck['family'] != VERSION or ck['progress']['step'] != 1800
                or p['source_sha256'] != rt.hash or json.loads(json.dumps(p)) != read(folder/'plan.json')
                or p['reference_noise_sha256'] != verify_noise(rt.device)
                or p.get('spatial_mixed', False) != bool(i)):
            raise ValueError(f'端点、噪声或混档策略不符 {folder}')
        model = upgrade(deepcopy(rt.model))
        model.load_state_dict(ck['state'], strict=True)
        if (model.layer_config.to_dict() != p['channel']
                or state_digest(model.semantic.state_dict()) != rt.source['semantic_slot']['state_sha256']):
            raise ValueError('语义底座或信道配置不匹配')
        models.append(model)
        plans.append(p)
    for key in ('reference_rotation_sha256', 'settings', 'scene_records', 'reference_noise_sha256'):
        if plans[0][key] != plans[1][key]:
            raise ValueError(f'配对来源不一致 {key}')
    x, y = [m.state_dict() for m in models]
    for key in x:
        if not key.startswith(CHANNEL + ('delivery_decoder.',)) and not torch.equal(x[key], y[key]):
            raise ValueError(f'其他权重不匹配 {key}')
    return models


def load_scene(rt, name, cfg):
    from .data import read_ply
    from .progressive_attribute_experiment import cache_scene
    from .successive_multiscene_inputs import make_scene
    raw = name.startswith('raw-')
    if not raw and name in rt.specs:
        return rt.load(name)
    root = read(cfg.manifest).get('root', '.')
    root = (cfg.manifest.parent/root).resolve()
    if raw:
        source = name[4:]
        record = rt.source['scene_records'][source]
        ply = root/'data/pretrained_3dgs'/source/'point_cloud/iteration_30000/point_cloud.ply'
        spec = dict(rt.specs[source], name=name, role='heldout', ply=str(ply))
    else:
        if not cfg.extra:
            raise ValueError('额外留出场景需要 --extra')
        record = rt.source['scene_records'][name]
        specs = read(cfg.extra)
        spec = next(x for x in specs['scenes'] if x['name']==name and x['role']=='heldout')
        for key in ('ply', 'source'):
            spec[key] = str((root/spec[key]).resolve())
    args = argparse.Namespace(**record, validation_views=0, test_views=len(record['test_view_names']),
                              net_bits_per_use=2., stream_camera_images=True, photo_pool=rt.host.photos)
    scene = make_scene(spec, *read_ply(spec['ply']), rt.model, args, rt.out, old=None if raw else record)
    if (scene.record['test_view_names'] != record['test_view_names'] or
            scene.record['camera_fingerprints']['test'] != record['camera_fingerprints']['test']):
        raise ValueError(f'测试视角不匹配 {name}')
    if rt.host.photos is not None:
        scene.reference.max_cache_bytes = rt.host.reference_limit
    cache = rt.host.cached_scene(rt.model, scene, rt.source['semantic_slot'], False,
                                lambda: cache_scene(rt.model, scene))
    return scene, cache


def check_reference(docs, values, path, trial, seed):
    if docs and len(docs) != 2:
        raise ValueError('两个端点必须一起核对')
    errors = {}
    for doc, key in zip(docs, ('00','11')):
        ref, = (r for r in doc['rows'] if (r['layer'], r['path'], r['trial'], r['seed'])==(2,path,trial,seed))
        view_error = max(abs(x-y) for a,b in zip(values[key]['per_view_source_photo'],
                                                  ref['per_view_source_photo'], strict=True)
                         for x,y in zip(a,b, strict=True))
        err = max(abs(values[key][m]-ref[m]) for m in METRICS)
        if err > .001 or view_error > .002:
            raise ValueError(f'原始端点重放超差 {key} {err} {view_error}')
        errors[key] = dict(mean=err, max_view=view_error)
    return errors


@torch.no_grad()
def evaluate(rt, models, cfg, sizes, name):
    from .geometry_endpoint_audit import decode_grid, profile
    from .prefix_feedback_experiment import score, retry_smaller
    from .progressive_attribute_evaluation import layout_for
    rt.host.headroom('load:'+name)
    scene, cache = load_scene(rt, name, cfg)
    views = [str(c.image_name) for c in scene.test_cameras]
    docs = []
    if name in rt.specs:
        docs = [read(run/'evaluation/test'/name/'summary.json') for run in (cfg.previous, cfg.current)]
        for model, doc in zip(models, docs):
            if doc['scope'] != 'test' or views != doc['views'] or doc['codec_id'] != model.identity():
                raise ValueError(f'存档或测试视角不一致 {name}')
    for model in models:
        model.set_scene_geometry(scene.geometry)
    grid = {str(i):m.delivery_decoder for i,m in enumerate(models)}
    data = cache['batches']
    if 'resident_batches' in cache:
        data = [x[..., :59+rt.model.cfg.latent_dim] for x in cache['resident_batches']]
    else:
        free = torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
        if sum(b.numel()*b.element_size() for b in data) < free/3:
            data = [b.to(rt.device) for b in data]
    layouts = layout_for(scene, 2, rt.settings.seed+700001, layers=3)
    if 'eval2' not in sizes:
        sizes['eval2'] = profile(rt, models, grid, scene, data, 2)
    publish(rt.out/name/'scene.json', dict(views=views, source=scene.spec['ply'], fingerprint=scene.fingerprint,
            count=len(scene.raw), batches=len(data), resident=data[0].is_cuda))
    summary = {}
    for path in ('finite_noiseless', 'awgn'):
        trials = []
        for trial in range(1 if path=='finite_noiseless' else rt.settings.trials):
            seed = rt.settings.seed+1000+trial
            def replay():
                torch.cuda.reset_peak_memory_stats()
                packets = decode_grid(models, grid, scene, data, layouts, rt.settings.snr, seed,
                                      path=='finite_noiseless', sizes['eval2'])
                return {k:score(x,scene.test_cameras,scene,rt.device) for k,x in packets.items()}
            rt.host.headroom('cross', scenes=[scene])
            start = time.perf_counter()
            values = retry_smaller(rt, sizes, ['eval2'], replay)
            errors = check_reference(docs, values, path, trial, seed)
            trials.append(values)
            seconds = time.perf_counter()-start
            publish(rt.out/name/f'{path}_{trial}.json', dict(path=path, seed=seed, trial=trial,
                    values=values, reference_errors=errors, groups=sizes['eval2'], seconds=seconds,
                    peak_mib=torch.cuda.max_memory_allocated()/2**20))
            print(name, path, trial, round(seconds,2), {k:round(v['photo_psnr'],4) for k,v in values.items()},
                  flush=True)
        summary[path] = {}
        for metric in METRICS:
            scores = {k:fmean(t[k][metric] for t in trials) for k in trials[0]}
            summary[path][metric] = dict(scores=scores, **effects(scores))
        publish(rt.out/name/'summary.json', summary)
    rt.scenes.clear()
    rt.caches.clear()
    return summary


def run(cfg):
    from .prefix_feedback_runtime import Runtime
    cfg.out.mkdir(parents=True, exist_ok=True)
    rt = Runtime(cfg.base, cfg.manifest, cfg.out)
    models = endpoints(rt, (cfg.previous, cfg.current))
    publish(rt.out/'plan.json', dict(steps=[1800,1800], ids=[m.identity() for m in models],
            base=rt.hash, scenes=cfg.scenes, snr=rt.settings.snr, trials=rt.settings.trials, tier=2,
            grid='channel then conditional decoder, 0 previous and 1 spatial mixed, fixed XYZ16',
            gpu=torch.cuda.get_device_name()))
    sizes, results = {}, {}
    for name in cfg.scenes:
        results[name] = evaluate(rt, models, cfg, sizes, name)
        gc.collect()
    publish(rt.out/'complete.json', results)


if __name__ == '__main__':
    from .cli import seed_all
    from .stable_raster import stable_rasterization
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'manifest', 'out', 'previous', 'current'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--scenes', nargs='+', default=['drjohnson','truck','playroom','bonsai'])
    parser.add_argument('--extra', type=Path)
    seed_all(42)
    with stable_rasterization():
        run(parser.parse_args())
