"""同一 G2 联合存档上的九任务梯度和独立 Adam 单步回放。只写诊断结果。"""
import argparse
from collections import defaultdict
from copy import deepcopy
import gc
import json
from pathlib import Path
import time

import torch

from .decoder_crosscheck import DECODER, SCENES, load_joint, publish, read


LAYOUTS = (1, 2, 3, 'mixed')
TASKS = ('clean', 'q1', 'q2', 'q3', 'mixed', 'q1_finite', 'q2_finite', 'q3_finite', 'mixed_finite')


def module_group(name):
    """几何分支的三个输出头分别统计。"""
    branch, layer, *parts = name.removeprefix(DECODER+'branches.').split('.')
    if branch not in ('geometry', 'dc', 'sh'):
        raise ValueError(name)
    if layer in ('spatial_context', 'heads'):
        layer += '.' + parts[0]
    return branch, layer


def gradient_report(samples):
    """内积矩阵可同时还原叠加照片旁路之前和之后的任务夹角。"""
    groups = defaultdict(list)
    if set(samples) != set(TASKS) or any(row.keys() != samples['clean'].keys() for row in samples.values()):
        raise ValueError('语义解码器梯度缺项')
    for key in samples['clean']:
        groups[module_group(key)].append(key)
    sums = {}
    for (branch, layer), keys in groups.items():
        rows = torch.stack([torch.cat([samples[t][k].reshape(-1) for k in keys]) for t in TASKS])
        rows = rows.double()
        gram = rows @ rows.T
        if not torch.isfinite(gram).all():
            raise FloatingPointError(layer)
        for group in (branch+'/'+layer, branch, 'all'):
            sums[group] = sums.get(group, 0.) + gram

    def report(g):
        sizes = g.diag().clamp_min(0.).sqrt()
        dots = g / (sizes[:, None] * sizes[None, :]).clamp_min(1.e-30)
        return dict(norm=sizes.tolist(), cosine=dots.clamp(-1., 1.).tolist())

    mix = torch.eye(len(TASKS), dtype=torch.double)
    mix[1:, 0] = 1.
    return dict(tasks=TASKS, modules={
        name: dict(gram=g.tolist(), primary=report(g), joint=report(mix @ g @ mix.T))
        for name, g in sums.items()})


def train_reference(pair, name, step):
    """各任务共享同一批训练相机。优先复现存档后的真实一步。"""
    picked = None
    with (pair/'control/metrics/loss.jsonl').open(encoding='utf8') as fp:
        for line in fp:
            row = json.loads(line)
            if row['scene'] == name and row['visit']['lane'] == 'joint' and not row['visit']['finite']:
                picked = row
                if row['step'] > step:
                    return picked
            if row['step'] >= 1800:
                break
    if picked is None:
        raise ValueError(f'找不到 {name} 的带噪训练记录')
    return picked


def cpu_gradients(model):
    return {k: p.grad.detach().cpu().clone() for k, p in model.named_parameters() if p.grad is not None}


def finite_groups(pair, gpu, sizes):
    """无噪声步还需对干净属性求导，复用同型号卡上该训练已实测的分批。"""
    path = pair/'control/runtime_sizes.json'
    if not path.exists() or read(pair/'profile_control/profile.json')['gpu'] != gpu:
        return {}
    actual = read(path)
    if actual['reason'] != 'CUDA OOM':
        return {}
    return {key: min(sizes[key], actual['sizes'][key]) for key in ('q1', 'q2', 'q3', 'mixed')}


def simulate(model, opt, saved, primary, photo, limit):
    """虚拟步沿用原 Adam 状态，未轮到的信道层保留 None 梯度。"""
    model.load_state_dict(saved['state'])
    opt.load_state_dict(deepcopy(saved['optimizer']))
    model.zero_grad(set_to_none=True)
    for name, p in model.named_parameters():
        if name in primary or name in photo:
            grad = primary.get(name, 0.) + photo.get(name, 0.)
            p.grad = grad.to(device=p.device, copy=True)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit, error_if_nonfinite=True)
    opt.step()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.zero_grad(set_to_none=True)
    model.load_state_dict(saved['state'])
    return state, float(norm)


def gradients(rt, scene, cache, saved, ref, sizes, directory, finite_sizes):
    from .cli import seed_all
    from .context_alternation import select_parameters
    from .prefix_feedback import Visit, masked_inputs, clean_pass, primary_pass
    from .prefix_feedback_experiment import optimizer, retry_smaller
    from .progressive_attribute_evaluation import layout_for, scene_layout

    model, cfg = rt.model, rt.settings
    index = {str(c.image_name): c for c in scene.cameras}
    cameras = [index[k] for k in ref['views']]
    if (len(cameras) != cfg.views_per_step or
            set(ref['views']).intersection(str(c.image_name) for c in scene.val_cameras)):
        raise ValueError('训练与验证需要独立相机')
    step = ref['step']
    if ref['noise_seed'] != cfg.seed+1000003*step:
        raise ValueError('原训练噪声不匹配')
    seed = cfg.seed + 1009*step
    model.set_scene_geometry(scene.geometry)
    rt.teacher.set_scene_geometry(scene.geometry)
    all_data = cache['resident_batches']
    mixed = scene_layout(scene, 3, seed)
    opt = optimizer(model, 'joint', cfg)
    photo, samples, states, log = {}, {}, {}, {}
    masked = None
    for i, task in enumerate(TASKS):
        clean, finite = i == 0, i > 4
        layout = LAYOUTS[(i-1) % 4] if not clean else 1
        cap = 3 if layout == 'mixed' else layout
        v = Visit('joint', layout, finite, cap, 0, SCENES.index(scene.name))
        layouts = mixed if layout == 'mixed' else layout_for(scene, cap, seed, layers=3)
        key = 'clean' if clean else task.removesuffix('_finite')
        if finite and key in finite_sizes:
            sizes[key] = min(sizes[key], finite_sizes[key])
        rt.host.headroom('train', step, [scene])

        def backward():
            nonlocal masked
            model.zero_grad(set_to_none=True)
            select_parameters(model, 'joint', layout)
            seed_all(ref['noise_seed'])
            if clean:
                return clean_pass(model, scene, all_data, cameras, sizes['clean'])
            if layout == 'mixed' and masked is None:
                masked = masked_inputs(rt.teacher, all_data, mixed, sizes['clean'])
            inputs = masked if layout == 'mixed' else all_data
            return primary_pass(model, scene, inputs, layouts, cameras, sizes[key], cfg,
                                rt.scales, v, step, rt.cal, cache)

        print(scene.name, 'gradient', task, 'start', flush=True)
        t0 = time.perf_counter()
        loss, stats = retry_smaller(rt, sizes, [key] if key != 'mixed' else [key, 'clean'], backward)
        g = cpu_gradients(model)
        samples[task] = {k: v for k, v in g.items() if k.startswith(DECODER)}
        item = dict(loss=float(loss), peak_mib=stats['peak_allocated_mib'], groups=sizes[key],
                    seconds=time.perf_counter()-t0)
        if clean:
            photo = g
            if len(g) != len(samples[task]):
                raise ValueError('照片旁路修改了信道')
        if not finite:
            states[task], item['norm'] = simulate(model, opt, saved, {} if clean else g, photo, rt.limit)
            if not clean and step == saved['step']+1 and ref['visit']['layout'] == layout:
                item['reproduction'] = dict(loss_abs=abs(item['loss']+log['clean']['loss']-ref['main_loss']),
                                            norm_abs=abs(item['norm']-ref['grad_norm']))
        model.zero_grad(set_to_none=True)
        log[task] = item
        publish(directory/'timings.json', log)
        print(scene.name, task, item, flush=True)
    report = gradient_report(samples)
    publish(directory/'gradients.json', report)
    return states


def check_receiver(state, changed):
    """恢复输入只允许在对应信道发生变化时重算。"""
    for k in state:
        if k.startswith('semantic.') and not k.startswith(DECODER) and not torch.equal(state[k], changed[k]):
            raise ValueError(f'语义编码器发生变化 {k}')


def decoder_outputs(semantic, inputs, weights):
    """五份解码参数重用同一批收包与空间采样，按原始高斯顺序输出。"""
    from .semantic_attribute_codec import reuse_decoder_geometry
    for y, active, xyz in inputs:
        with reuse_decoder_geometry(semantic):
            for name, params in weights.items():
                attributes = torch.func.functional_call(semantic.semantic_decoder, params, (y, active, xyz))
                yield name, torch.cat((xyz, attributes), -1)[active]


@torch.no_grad()
def virtual_scores(rt, scene, cache, origin, states, sizes, directory, archive):
    from .attribute_context_layout import masked_batch
    from .data import to_raw
    from .prefix_feedback_experiment import score
    from .progressive_attribute_evaluation import layout_for, scene_layout, decode_cached

    model, cfg, device = rt.model, rt.settings, rt.device
    model.eval().requires_grad_(False)
    model.active_stage = None
    model.set_scene_geometry(scene.geometry)
    cameras = scene.val_cameras
    if archive['views'] != [str(c.image_name) for c in cameras]:
        raise ValueError('验证视角不匹配')
    for state in states.values():
        check_receiver(origin, state)
    weights = {donor: {k[len(DECODER):]: v.to(device) for k, v in state.items() if k.startswith(DECODER)}
               for donor, state in states.items()}
    base = [x[..., :59+model.cfg.latent_dim] for x in cache['resident_batches']]
    results = {}
    mixed_data = None
    for i, target in enumerate(TASKS):
        clean, finite = i == 0, i > 4
        layout = LAYOUTS[(i-1) % 4] if not clean else 1
        cap = 3 if layout == 'mixed' else layout
        key = 'eval2' if layout == 'mixed' else f'eval{cap}'
        task = 'clean' if clean else ('finite_noiseless' if finite else 'awgn')
        ref = next(r for r in archive['rows'] if r['layer'] == ('semantic' if clean else layout)
                   and r['path'] == task and r['trial'] == 0)
        model.load_state_dict(origin)
        if layout == 'mixed':
            layouts = scene_layout(scene, cap, cfg.seed+700001)
            if mixed_data is None:
                mixed_data = [masked_batch(model, x, q) for x, q in zip(base, layouts, strict=True)]
            data = mixed_data
        else:
            layouts = layout_for(scene, cap, cfg.seed+700001, layers=3)
            data = base
        model.spatial_eval_groups = sizes[key]
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        inputs = []

        def receive():
            return decode_cached(model, scene, data, layouts, cfg.snr, ref['seed'],
                                 noiseless=finite, clean=clean)[0]

        hook = model.semantic.semantic_decoder.register_forward_pre_hook(
            lambda module, args: inputs.append(args))
        try:
            raw = receive()
        finally:
            hook.remove()
        baseline = score(raw, cameras, scene, device)
        error = max(abs(ref[k]-baseline[k]) for k in ('photo_psnr', 'source_psnr'))
        if not inputs or error > 0.0005:
            raise ValueError(f'基准重放不匹配 {target} {error}')
        del raw
        entry = dict(original=baseline, reference_error=error, decoder={}, full={})
        # 同一任务内保持收包完全一致。逐个替换解码器，重用实际恢复的 latent。
        pieces = defaultdict(list)
        for donor, features in decoder_outputs(model.semantic, inputs, weights):
            pieces[donor].append(to_raw(features, scene.geometry, model))
        for donor in states:
            entry['decoder'][donor] = score(torch.cat(pieces.pop(donor)), cameras, scene, device)
        del inputs
        for donor, state in states.items():
            if clean or donor == 'clean' or (donor in ('q2', 'q3') and int(donor[1]) > cap):
                entry['full'][donor] = entry['decoder'][donor]
            else:
                model.load_state_dict(state)
                entry['full'][donor] = score(receive(), cameras, scene, device)
        torch.cuda.synchronize()
        entry.update(groups=sizes[key], seconds=time.perf_counter()-t0,
                     peak_mib=torch.cuda.max_memory_allocated()//2**20, seed=ref['seed'])
        results[target] = entry
        publish(directory/'virtual.json', results)
        print(scene.name, 'virtual', target, 'sec', round(entry['seconds'], 2), 'MiB', entry['peak_mib'],
              'decoder photo delta', [round(r['photo_psnr']-baseline['photo_psnr'], 6)
                                      for r in entry['decoder'].values()], flush=True)
    model.load_state_dict(origin)


def run(cfg):
    from .cli import seed_all
    from .optimization import preserved_rng
    from .prefix_feedback_runtime import Runtime
    from .prefix_feedback_experiment import sizes_from

    directory = cfg.out/f'step_{cfg.step:06d}'/'interference'/cfg.scene
    directory.mkdir(parents=True, exist_ok=True)
    seed_all(42)
    rt = Runtime(cfg.pair/'base', cfg.pair/'scenes.json', directory)
    saved, sha = load_joint(cfg.pair, cfg.step, rt)
    sizes = sizes_from(cfg.pair, rt.hash)
    finite_sizes = finite_groups(cfg.pair, torch.cuda.get_device_name(rt.device), sizes)
    scene, cache = rt.load(cfg.scene)
    ref = train_reference(cfg.pair, cfg.scene, cfg.step)
    archive = read(cfg.pair/'control'/'evaluation'/f'step_{cfg.step:06d}'/cfg.scene/'summary.json')
    rt.model.load_state_dict(saved['state'])
    if archive['codec_id'] != rt.model.identity():
        raise ValueError('验证权重不匹配')
    plan = dict(sha=sha, source=rt.hash, step=cfg.step, scene=cfg.scene, settings=sizes.copy(),
                finite_groups_from_training=finite_sizes,
                training_ref=ref['step'], training_views=ref['views'], train_seed=ref['noise_seed'],
                validation_views=archive['views'], validation='fixed XYZ16, scales, archived trial 0',
                donors='clean alone or a single AWGN training task including its clean photo branch')
    publish(directory/'plan.json', plan)
    with preserved_rng(rt.device):
        states = gradients(rt, scene, cache, saved, ref, sizes, directory, finite_sizes)
        gc.collect()
        torch.cuda.empty_cache()
        virtual_scores(rt, scene, cache, saved['state'], states, sizes, directory, archive)
    if rt.model.identity() != archive['codec_id']:
        raise ValueError('原存档未恢复')
    publish(directory/'complete.json', dict(sha=sha, sizes=sizes, restored=True))


if __name__ == '__main__':
    from .stable_raster import stable_rasterization
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scene', choices=SCENES, required=True)
    torch.set_num_threads(4)
    with stable_rasterization():
        run(parser.parse_args())
