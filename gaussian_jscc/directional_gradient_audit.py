"""q1 方向监督单步回放。保留存档与 Adam 历史，只在内存构造候选更新。"""
import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from unittest.mock import patch

import torch

from . import directional_supervision as direction
from .attribute_context_layout import context_visits
from .attribute_neighborhood import neighborhood
from .codeword_sensitivity import pixel_probes
from .position_delivery import delivered_positions
from .progressive_attribute_snr_check import endpoint_scene
from .refinement_views import RefinementViewCycle
from .rendering import render
from .stable_raster import stable_rasterization
from .wire_gradient_audit import flatten, restore, training


RATIOS = (0., .05, .1, .2, .5)


def cadence(plan):
    """复现 q1 相机轮换。只模拟抽样，有限符号无噪声照常推进相机序列。"""
    seed = plan['settings']['seed']
    settings = plan['directional_protection']
    names = {s['name']: plan['scene_records'][s['name']]['train_view_names']
             for s in plan['selected_scenes'] if s['role'] == 'train'}
    count = len(names)
    phase_index = next(i for i, p in enumerate(plan['schedule']) if p['stage'] == 1 and p['phase'] == 'render')
    step = sum(p['steps'] for p in plan['schedule'][:phase_index])
    phase = plan['schedule'][phase_index]
    visits = context_visits(phase['uniform_awgn_steps']//count, phase['uniform_finite_steps']//count)
    cycles = {s: RefinementViewCycle(views, seed, s, phase_index) for s, views in names.items()}
    if len(visits)*count != phase['steps']:
        raise ValueError('q1 轮换与存档步数不符')
    noisy = []
    for finite, mixed in visits:
        for scene, cycle in cycles.items():
            step += 1
            cameras = cycle.next(plan['settings']['views_per_step'])
            if not finite:
                rng = torch.Generator().manual_seed(2**33 + seed + 1000003*step)
                order = torch.randperm(len(cameras), generator=rng)[:settings['views_per_probe']]
                noisy.append((scene, [cameras[i] for i in order.tolist()], mixed))

    def summary(stride, per_scene):
        used = {s: set() for s in names}
        hits, retained = [], 0
        for i, (scene, cameras, mixed) in enumerate(noisy):
            if (i//count if per_scene else i) % stride == 0:
                hits.append(i)
                retained += int(mixed)
                used[scene].update(cameras)
        gaps = [b-a-1 for a, b in zip(hits, [*hits[1:], len(noisy)])]
        return dict(updates=len(hits), retention=retained, longest_gap=max(gaps),
                    distinct_views={k: len(v) for k, v in used.items()})

    return dict(awgn=len(noisy), pool={s: len(v) for s, v in names.items()},
                original=(summary(settings['stride_global_awgn'], False) if 'stride_global_awgn' in settings
                          else summary(settings['stride_per_scene'], True)),
                global_stride={str(n): summary(n, False) for n in (8, 4, 2, 1)})


def branches(layer, optimizer, extra, limit, ratios=RATIOS):
    cosines, rows = branch_grid(layer, optimizer, {direction.VIEWS: extra}, limit, ratios)
    return cosines[direction.VIEWS], rows


@torch.no_grad()
def branch_grid(layer, optimizer, gradients, limit, ratios):
    """每个候选都从同一组参数、主梯度和 Adam 矩出发。返回只差保护层的模型。"""
    trainable = [p for group in optimizer.param_groups for p in group['params']]
    protected = list(layer.parameters())
    ids = {id(p) for p in protected}
    if not ids.issubset(map(id, trainable)) or ratios[0] != 0:
        raise ValueError('需要包含保护层的优化器和零附加梯度对照')
    main = flatten(p.grad for p in protected).double()
    a = main.norm()
    aux_by_count = {count: flatten(extra).double() for count, extra in gradients.items()}
    cosines = {}
    for count, aux in aux_by_count.items():
        b = aux.norm()
        if not (a > 0 and b > 0 and torch.isfinite(a+b)):
            raise ValueError('方向或主梯度异常')
        cosines[count] = float((main @ aux)/(a*b))
    before = flatten(protected).double()
    initial = [p.clone() for p in trainable]
    grads = [p.grad.clone() if p.grad is not None else None for p in trainable]
    history = copy.deepcopy(optimizer.state_dict())
    others = [p for p in trainable if id(p) not in ids]
    results = []
    # 只有一个零附加项，所有视角数共用它。候选之间不累积动量或参数变化。
    grid = [(next(iter(gradients)), 0.)]
    grid.extend((count, r) for count in gradients for r in ratios[1:])
    for count, ratio in grid:
        extra, aux = gradients[count], aux_by_count[count]
        for p, value, g in zip(trainable, initial, grads, strict=True):
            p.copy_(value)
            p.grad = None if g is None else g.clone()
        optimizer.load_state_dict(copy.deepcopy(history))
        scale = float(ratio*a/aux.norm())
        for p, g in zip(protected, extra, strict=True):
            p.grad.add_(g, alpha=scale)
        achieved = (flatten(p.grad for p in protected).double()-main).norm()/a
        norm = torch.nn.utils.clip_grad_norm_(trainable, limit, error_if_nonfinite=True)
        optimizer.step()
        delta = flatten(protected).double()-before
        if not ratio:
            ref, other_values = delta, [p.clone() for p in others]
        elif any(not torch.equal(p, v) for p, v in zip(others, other_values, strict=True)):
            raise ValueError('全局裁剪或优化器改变了保护层以外的参数，无法单独归因')
        row = dict(ratio=ratio, supervision_views=count if ratio else 0,
                   measured=float(achieved), grad_norm=float(norm),
                   update_norm=float(delta.norm()), relative_change=float((delta-ref).norm()/ref.norm()),
                   main_linear=float(delta @ main), direction_linear=float(delta @ aux),
                   reference_direction_linear=float(ref @ aux))
        results.append((row, copy.deepcopy(layer.state_dict())))
    return cosines, results


def mean_probe(parts):
    """同一批点和噪声下，先求组损失的算术平均。比例校准留给 branch_grid。"""
    if any(p.offset != parts[0].offset or len(p.cameras) != direction.VIEWS for p in parts):
        raise ValueError('分组监督的高斯行数或每组视角数不一致')
    merged = copy.copy(parts[0])
    merged.cameras = [camera for p in parts for camera in p.cameras]
    merged.grad = [torch.stack(gs).mean(0) for gs in zip(*(p.grad for p in parts), strict=True)]
    merged.sums = torch.stack([p.sums for p in parts]).mean(0)
    return merged


class PairedProbes:
    """共享一次主损失与分块重放，用嵌套的训练相机集合比较方向监督。"""

    def __init__(self, base, counts, task, model, tier, scene, cameras, snr, seed, calibration,
                 *, compare_groups=False):
        if (counts[0] != direction.VIEWS or list(counts) != sorted(set(counts))
                or counts[-1] > len(cameras) or calibration.get('weight') != 0.):
            raise ValueError('应从原始监督视角数开始递增，并单独保留主梯度')
        self.task = task
        self.probes = {}
        self.parts = []
        self.noise_seed = seed + 2**40 + 1000033
        order = torch.randperm(len(cameras), generator=torch.Generator().manual_seed(seed)).tolist()
        for count in counts:
            probe = base(task, model, tier, scene, cameras, snr, seed, calibration)
            probe.cameras = [cameras[i] for i in order[:count]]
            self.probes[count] = probe
        if compare_groups:
            if len(counts) < 2 or any(n % direction.VIEWS for n in counts):
                raise ValueError('分组对照需要至少一个大于四且能按四等分的视角数')
            self.parts.append(self.probes[direction.VIEWS])
            for start in range(direction.VIEWS, counts[-1], direction.VIEWS):
                probe = base(task, model, tier, scene, cameras, snr, seed, calibration)
                probe.cameras = [cameras[i] for i in order[start:start+direction.VIEWS]]
                self.parts.append(probe)
        self.active = [*self.probes.values(), *self.parts[1:]]
        self.times = {}
        self.events = {p: [] for p in self.active}

    def backward_scene(self, points):
        loss = self.task.backward_scene(points)
        if points.is_cuda:
            torch.cuda.synchronize(points.device)

        def project(probe):
            start = time.perf_counter()
            probe.probe = pixel_probes(points, probe.cameras, probe.scene, 1, probe.rng)[0]
            if points.is_cuda:
                torch.cuda.synchronize(points.device)
            self.times[probe] = time.perf_counter()-start

        for probe in self.probes.values():
            project(probe)
        if self.parts:
            # 分组时延续上一组的像素符号序列，在每个对照视角上使用完全相同的符号。
            for previous, current in zip(self.parts, self.parts[1:]):
                current.rng.set_state(previous.rng.get_state())
                project(current)
            for n, probe in self.probes.items():
                last = self.parts[n//direction.VIEWS-1]
                if not torch.equal(last.rng.get_state(), probe.rng.get_state()):
                    raise ValueError('分组和合并投影的随机序列不匹配')
            # 监督噪声独立于所有 RGB 投影，所有分组和候选共享同一份噪声。
            for probe in self.active:
                probe.rng.manual_seed(self.noise_seed)
            return loss
        # 像素投影消耗的随机数随视角数改变。沿用旧四视角投影后的状态，
        # 保证所有视角数在每个原批次上都使用与历史回放相同的独立 AWGN。
        state = self.probes[direction.VIEWS].rng.get_state()
        for probe in self.probes.values():
            probe.rng.set_state(state)
        return loss

    def observe(self, *args, **kwargs):
        for probe in self.active:
            timed = bool(self.parts) and probe.probe.is_cuda
            if timed:
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
            probe.observe(*args, **kwargs)
            if timed:
                stop.record()
                self.events[probe].append((start, stop))

    def finish(self):
        self.metrics = {k: dict(p.finish(), projection_seconds=self.times[p]) for k, p in self.probes.items()}
        if self.parts:
            # finish 已经读取了 GPU 上的归约量，可直接汇总每批反传用时。
            seconds = {p: sum(a.elapsed_time(b) for a, b in events)/1000 for p, events in self.events.items()}
            for n, pooled in list(self.probes.items()):
                self.metrics[n]['direction_backward_seconds'] = seconds[pooled]
                parts = self.parts[:n//direction.VIEWS]
                if len(parts) == 1:
                    continue
                if any(not torch.equal(p.rng.get_state(), pooled.rng.get_state()) for p in parts):
                    raise ValueError('方向监督噪声序列不匹配')
                grouped = mean_probe(parts)
                key = f'grouped_{n}'
                self.probes[key] = grouped
                a, b = flatten(pooled.grad).double(), flatten(grouped.grad).double()
                self.metrics[key] = dict(grouped.finish(), groups=len(parts),
                    projection_seconds=sum(self.times[p] for p in parts),
                    direction_backward_seconds=sum(seconds[p] for p in parts),
                    pooled_gradient_cosine=float((a @ b)/(a.norm()*b.norm())))
        return self.metrics[direction.VIEWS]


def replay(model, opt, scene, cache, cameras, scales, settings, index, seed, limit, counts, ratios,
           *, compare_groups=False):
    base = direction.DirectionalUpdate
    holder = []

    def capture(*args):
        task = PairedProbes(base, counts, *args, compare_groups=compare_groups)
        holder.append(task)
        return task

    opt.zero_grad(set_to_none=True)
    training.seed_all(seed)
    # 仍走正式训练的重放、邻域掩码与独立噪声采样。暂时将附加项系数置零，分开取梯度。
    with patch.object(direction, 'DirectionalUpdate', capture):
        training.train_update(
            model, scene, cache, dict(stage=1, phase='render'), 42, cameras, scales, settings, index,
            global_step=seed, direction_calibration={'weight': 0.})
    task, = holder
    grads = {k: p.grad for k, p in task.probes.items()}
    cosines, candidates = branch_grid(model.protection[0], opt, grads, limit, ratios)
    if compare_groups:
        for row, _ in candidates:
            key = row['supervision_views']
            if key:
                row['supervision_views'] = len(task.probes[key].cameras)
                row['view_groups'] = task.metrics[key].get('groups', 1)
            else:
                row['view_groups'] = 0
    opt.zero_grad(set_to_none=True)
    model.eval()
    return dict(cosine=cosines[direction.VIEWS], probe=task.metrics[direction.VIEWS],
                cosines=cosines, probes=task.metrics), candidates


def decode(model, scene, data, tiers, rng):
    device = next(model.parameters()).device
    data, q = data.to(device), tiers.to(device)
    pred, _, wire = model.forward_cached(data[..., :59], data[..., 59:], q, 10., generator=rng)
    raw = training.to_raw(pred[q > 0], scene.geometry, model)
    return raw, q > 0, wire


@torch.no_grad()
def cache_packet(model, data, tiers):
    """只复用所有候选相同的保护前码字、量程和几何。"""
    device = next(model.parameters()).device
    data, q = data.to(device), tiers.to(device)
    if model.training or int(q.max()) != 1:
        raise ValueError('仅允许缓存评估模式的 q1 码字')
    side = delivered_positions(data[..., :3], q, model.cfg)
    graph = neighborhood(model.neighbor, side, q > 0)
    details = {}
    _, scales = model.encode(data[..., 59:], q, 10., xyz=side, graph=graph, encoding_details=details)
    return details['canonical'], scales, side, graph


def decode_packet(model, scene, packet, tiers, rng):
    canonical, scales, side, graph = packet
    q = tiers.to(side.device)
    z = model.protection[0](canonical)
    received = model.transmit(z, 10., generator=rng)
    wire = dict(canonical=canonical, transmitted=z, received=received)
    y, _ = model.receive(received, scales, q, side, 10., graph=graph, wire_details=wire,
                         wire_target=canonical, noise_variance=10**(-10./10)/2)
    pred = model.semantic.decode(y, q > 0, side)
    return training.to_raw(pred[q > 0], scene.geometry, model), q > 0, wire


@torch.no_grad()
def sensitivity(model, scene, batches, cameras, seed):
    """以主损失更新后的同一解码器为基准，固定独立视角、探针和噪声下的局部导数。"""
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    points = torch.cat([decode(model, scene, d, q, rng)[0] for d, q in batches])
    probe = pixel_probes(points, cameras, scene, 1, rng)[0]
    del points
    rng.manual_seed(seed)
    start, weights = 0, []
    for d, q in batches:
        with torch.enable_grad():
            raw, active, wire = decode(model, scene, d, q, rng)
            g, = torch.autograd.grad(raw, wire['canonical_received'], probe[start:start+len(raw)])
        start += len(raw)
        weights.append(g[active].detach())
        del raw, wire, g
    if start != len(probe):
        raise ValueError('方向投影行数不一致')
    return weights


@torch.no_grad()
def evaluate(model, scene, batches, cameras, weights, seed, *, decoder=decode):
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    points = []
    values = torch.zeros(3, dtype=torch.float64, device=device)
    for (d, q), g in zip(batches, weights, strict=True):
        raw, active, wire = decoder(model, scene, d, q, rng)
        error = (wire['canonical_received']-wire['canonical'])[active].double()
        noise = (wire['received']-wire['transmitted'])[active].double()
        values[0] += (g*error).sum(-1).square().sum()
        values[1] += (g*noise).sum(-1).square().sum()
        values[2] += error.square().sum()
        points.append(raw)
    points = torch.cat(points)
    views = []
    for camera in cameras:
        rgb = render(points, camera, scene.degree, scene.white_background).double()
        row = {}
        for label, target in [('source', scene.reference.get(camera, device)),
                              ('photo', camera.original_image[:3].to(device))]:
            mse = (rgb-target).square().mean()
            row[label+'_mse'] = float(mse)
            row[label+'_psnr'] = float(-10*mse.log10())
        views.append(row)
    projected, plain, energy = values.tolist()
    return dict(seed=seed, projected=projected, plain=plain, energy=energy,
                **{k: sum(v[k] for v in views)/len(views) for k in views[0]}, views=views)


def check_scene(args, scene, cache, index, case, restored):
    model, opt, plan, scales, meta = restored
    seed = args.seed+10007*index
    settings = argparse.Namespace(**plan['settings'], grouped_attribute_supervision=False,
                                  local_response_weight=plan['local_response']['weight'],
                                  stable_context_render=True, directional_protection=True,
                                  block_directional_power=model.protection[0].block_power,
                                  q1_render_groups=args.groups)
    n = settings.views_per_step
    order = random.Random(seed).sample(scene.cameras, n+direction.VIEWS+args.views)
    train, probe, test = order[:n], order[n:n+direction.VIEWS], order[n+direction.VIEWS:]
    names = [str(c.image_name) for c in order]
    excluded = set(scene.record['validation_view_names']) | set(scene.record['test_view_names'])
    if len(set(names)) != len(names) or excluded.intersection(names):
        raise ValueError('训练、投影和独立评估视角应互斥，并且仅取自训练相机')
    now = time.perf_counter()
    info, candidates = replay(model, opt, scene, cache, train, scales, settings, index, seed,
                              plan['render_stability']['render_parameter_grad_limit'],
                              args.supervision_views, args.ratios, compare_groups=args.compare_groups)
    info.update(case=case, step=meta['step'], scene=scene.name, seed=seed, cameras=names, trials=[])
    print(scene.name, case, 'replay', round(time.perf_counter()-now, 2), 'cos', info['cosines'], flush=True)
    layout = training.layout_for(scene, 1, seed, layers=model.layer_config.layer_count)
    data, tiers, _ = training.group_q1_render(cache['batches'], layout, args.groups)
    batches = list(zip(data, tiers, strict=True))
    layer = model.protection[0]
    layer.load_state_dict(candidates[0][1])
    weights = sensitivity(model, scene, batches, probe, seed+10)
    cached = [(cache_packet(model, data, q), q) for data, q in batches] if len(args.supervision_views) > 1 else None
    path = args.out/f'{scene.name}_{case}.json'
    for i in range(args.trials):
        rows = []
        for j, (candidate, state) in enumerate(candidates):
            layer.load_state_dict(state)
            row = dict(candidate, **evaluate(model, scene, cached or batches, test, weights, seed+20+i,
                                             decoder=decode_packet if cached else decode))
            if not j and not i:
                # 完整重复一次零附加项，量出同条件下的数值波动。
                info['repeat'] = evaluate(model, scene, batches, test, weights, seed+20+i)
                if cached and any(row[k] != v for k, v in info['repeat'].items()):
                    raise ValueError('缓存与完整收发路径的零附加项结果不一致')
            rows.append(row)
            print(scene.name, case, i, row['supervision_views'], row['ratio'],
                  *([f"groups={row['view_groups']}"] if args.compare_groups else []),
                  'step%', round(100*row['relative_change'], 4),
                  'proj%', round(100*(row['projected']/rows[0]['projected']-1), 6),
                  'source/photo', *(round(row[k]-rows[0][k], 8) for k in ('source_psnr', 'photo_psnr')),
                  'sec', round(time.perf_counter()-now, 1), flush=True)
        info['trials'].append(rows)
        training.json_write(path, info)
    return path.name


def run(args):
    device = torch.device('cuda', 0)
    torch.cuda.set_per_process_memory_fraction(.90)
    torch.set_num_threads(4)
    if any(args.out.resolve().is_relative_to(p.resolve().parent.parent) for p in args.checkpoint):
        raise ValueError('回放目录应与训练目录分开')
    args.out.mkdir(exist_ok=True, parents=True)
    cases = [restore(p, device) for p in args.checkpoint]
    base = cases[0][2]
    for model, _, plan, scales, meta in cases:
        if (meta['tier'] != 1 or model.protection is None or 'directional_protection' not in plan
                or not training._same_q1_inputs(base, plan) or scales != cases[0][3]):
            raise ValueError('需要相同输入和语义底座的 q1 方向保护渲染阶段存档')
    specs = [s for s in base['selected_scenes'] if s['role'] == 'train']
    protocol = dict(cases=[c[-1] for c in cases], seed=args.seed, scenes=[s['name'] for s in specs],
                    ratios=list(args.ratios), trials=args.trials, groups=args.groups, snr=10,
                    layout='uniform q1, XYZ16', train_views=base['settings']['views_per_step'],
                    probe_views=direction.VIEWS, evaluation_views=args.views,
                    samples='disjoint training views, independent AWGN, one Adam step per scene and arm')
    if len(args.supervision_views) > 1:
        protocol.update(supervision_views=list(args.supervision_views),
                        training_noise='shared from original four-view probe, nested camera order and RGB signs')
    if args.compare_groups:
        protocol.update(view_group_size=direction.VIEWS,
                        comparison='one pooled projection vs mean of group losses before gradient calibration',
                        training_noise='dedicated AWGN generator, shared across probes, disjoint from RGB signs')
    file = args.out/'plan.json'
    if file.exists() and json.loads(file.read_text()) != protocol:
        raise ValueError('回放配置与已有计划不一致')
    training.json_write(file, protocol)
    host = training.ChannelHost(args.out, device=device, memory_fraction=.90)
    completed = []
    with stable_rasterization(base['render_stability']['bin_budget_bytes']):
        for index, spec in enumerate(specs):
            scene = None
            for case, path in enumerate(args.checkpoint):
                old = args.out/f"{spec['name']}_{case}.json"
                if old.exists() and len(json.loads(old.read_text())['trials']) == args.trials:
                    completed.append(old.name)
                    continue
                host.check_gpu(index)
                model = cases[0][0]
                if scene is None:
                    print('Loading', spec['name'], flush=True)
                    scene = endpoint_scene(spec, base, model, args.out, stream_images=True)
                    if host.directory:
                        scene.reference.max_cache_bytes = host.reference_limit
                    cache = host.cached_scene(model, scene, base['semantic_slot'], True,
                                              lambda: training.cache_scene(model, scene, local_response=True))
                current = restore(path, device)
                if current[-1]['sha256'] != cases[case][-1]['sha256']:
                    raise ValueError('输入存档在回放期间发生改变')
                completed.append(check_scene(args, scene, cache, index, case, current))
                del current
            if scene is not None:
                host.release([scene])
                del scene, cache
    for p, case in zip(args.checkpoint, cases, strict=True):
        if hashlib.sha256(p.read_bytes()).hexdigest() != case[-1]['sha256']:
            raise ValueError('存档变化')
    training.json_write(args.out/'complete.json', dict(files=completed, peak=torch.cuda.max_memory_allocated(),
                                                       cadence=cadence(base)))
    print('Complete', completed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--groups', type=int, default=8)
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--views', type=int, default=12)
    parser.add_argument('--supervision-views', type=int, nargs='+', default=[direction.VIEWS],
                        help='嵌套的训练监督相机数，以原来的 4 视角为首项')
    parser.add_argument('--ratios', type=float, nargs='+', default=RATIOS, help='梯度范数比，零为对照')
    parser.add_argument('--compare-groups', action='store_true',
                        help='额外按每四个训练视角计算方向损失，并在校准梯度前平均')
    parser.add_argument('--seed', type=int, default=73451)
    args = parser.parse_args()
    if min(args.groups, args.views, args.trials) < 1:
        parser.error('合批数、评估相机数和噪声次数应为正')
    if (args.ratios[0] != 0. or any(not math.isfinite(r) or r <= 0. for r in args.ratios[1:])
            or len(set(args.ratios)) != len(args.ratios)):
        parser.error('梯度比例应由零对照和不重复的正数构成')
    run(args)
