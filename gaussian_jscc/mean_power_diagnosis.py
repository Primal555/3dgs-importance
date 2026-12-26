"""用同一收包扫描保护倍率，并在逆变换后检查同组误差的渲染代价。"""
from pathlib import Path

import torch

from .block_direction import RATIO, Segment
from .block_direction_replay import mixed_delivery, render_mixed
from .budgeted_allocation_evaluation import tier_hash
from .codeword_sensitivity import pixel_probes, pullback
from .data import Geometry
from .direction_distill_replay import NAMES, frozen_deliveries, packet_digest, real_views, render_paths
from .independent_direction import LOCAL
from .independent_direction_training import TRAIN, arguments, check_source
from .known_direction_replay import Delivery
from .mean_power import VERSION, MeanPowerDirection
from .mean_power_replay import power_signals
from .online_geometry_scene import decoded_scene, receiver_batches
from .online_geometry_training import digest, load, read, render, write
from .paired_receiver import SNR, WIDTH
from .spatial_error_correlation import regroup
from .stable_raster import stable_rasterization


EXTRA = {'a100': 1., 'a115': 1.15, 'a125': 1.25, 'a145': 1.45, 'a160': 1.60, 'a200': 2.}
PAIRED = ('fixed_ratio', 'independent', 'matched_gain')
SEEDS = (32167, 57041, 79631)
REFS = ('source', 'photo', 'zero_attribute_noise')
METRICS = ('point', 'group', 'point_centered', 'group_centered')


def trial_indices(groups, draws, mode, seed):
    """每个点保留全套试次，整组重排与逐点重排共用相同的物理分组。"""
    if mode not in ('group', 'point'):
        raise ValueError('重排单位无效')
    counts = groups.bincount()
    if not torch.equal(groups, torch.arange(len(counts), device=groups.device).repeat_interleave(counts)):
        raise ValueError('组内行号必须连续')
    original = torch.arange(draws, device=groups.device)[:, None, None].expand(-1, len(groups), 1)
    index = regroup(original, counts.cpu().numpy(), 'block' if mode == 'group' else 'point', seed)
    if not torch.equal(index.sort(0).values, original):
        raise ValueError('重排改变了单点的观测集合')
    return index.squeeze(-1)


def projected_energy(p, ids, size):
    """p 为点、探针、试次。先组内求和再平方会保留组内交叉项。"""
    pooled = p.new_zeros(size, *p.shape[1:]).index_add_(0, ids, p)
    def energy(x):
        return x.square().sum((0, 2), dtype=torch.float64)
    return torch.stack([energy(p), energy(pooled), energy(p-p.mean(-1, keepdim=True)),
                        energy(pooled-pooled.mean(-1, keepdim=True))])


@torch.no_grad()
def response(attr, scene, tx, rx, spec, cameras, groups, signals, obs, chunk):
    """用当前布局重新求导。逐点和组内预测在完全相同的 4 份噪声与像素投影上计算。"""
    draws = spec['attribute_draws']
    count = spec['validation_probes_per_draw']
    seed = spec['selection_seed']+3
    rng = torch.Generator(device=groups.device).manual_seed(seed)
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    clean = tx.clean.received
    totals = {k: clean.new_zeros(len(METRICS), len(draws), count, dtype=torch.float64) for k in signals}
    for i, draw in enumerate(draws):
        packet = tx.draw(attr, draw)
        points = decoded_scene(attr, packet, rx, chunk)
        probes = pixel_probes(points, cameras, scene, count, rng)
        del points
        for rows, _, live, z, scales, q, xyz in receiver_batches(packet, rx, chunk, rx.unit):
            # 每个批次包含若干完整物理块，保护组不会跨越批次。
            ids = groups[rows]-groups[rows.start]
            size = len(ids)//LOCAL+len(live)  # 每个物理块最多多出一个短尾组。
            g = pullback(attr, z, scales, q, xyz, live, rx, geom, probes[:, rows])
            tail = None
            if g.shape[-1] > WIDTH:
                sl = slice(WIDTH, g.shape[-1])
                tail = torch.bmm(g[:, :, sl], (obs[:, rows, sl]-clean[rows, sl]).permute(1, 2, 0))
            for k, x in signals.items():
                p = torch.bmm(g[:, :, :WIDTH], (x[:, rows]-clean[rows, :WIDTH]).permute(1, 2, 0))
                if tail is not None:
                    p.add_(tail)
                totals[k][:, i] += projected_energy(p, ids, size)
        del probes, packet
        print(scene.name, 'probes', i+1, '/', len(draws), flush=True)
    stats = {k: t.mean((1, 2))/len(draws) for k, t in totals.items()}
    if not all(torch.isfinite(t).all() for t in stats.values()) or (stats['natural'] <= 0).any():
        raise FloatingPointError('无效的渲染响应估计')
    return dict(seed=seed, probes_per_draw=count, chunk=chunk, metrics=list(METRICS),
                by_probe={k: t.tolist() for k, t in totals.items()},
                ratio={k: dict(zip(METRICS, (t/stats['natural']).tolist())) for k, t in stats.items()})


def scores(errors):
    result = {}
    for name, array in errors.items():
        x = torch.tensor(array, dtype=torch.float64)
        if x.ndim != 3 or x.size(-1) != len(REFS) or not torch.isfinite(x).all() or x.min() <= 0:
            raise FloatingPointError('回放 MSE 或参照图无效')
        result[name] = {r: dict(db=float((-10*y.log10()).mean()), mse=float(y.mean()))
                        for r, y in zip(REFS, x.unbind(-1), strict=True)}
    return result


def compare(original, shuffled):
    """分别保留跨组与组内重排的影响，正值表示进一步打散后画质上升。"""
    out = {}
    for k in PAIRED:
        out[k] = {}
        for ref in REFS:
            base = original[k][ref]['db']
            group = [a['group']['scores'][k][ref]['db'] for a in shuffled]
            point = [a['point']['scores'][k][ref]['db'] for a in shuffled]
            out[k][ref] = dict(group_minus_intact=sum(group)/len(group)-base,
                               point_minus_intact=sum(point)/len(point)-base,
                               point_minus_group=sum(p-g for g, p in zip(group, point))/len(group))
    return out


@torch.no_grad()
def evaluate(args, model, calibrated, out, geometry, attr, scene, tx, rx, spec, archive, teacher, valid):
    mixed = args.mixed_checkpoint is not None
    if mixed:
        attr, tx, rx, q, segments, fields, step = mixed_delivery(args, geometry, attr, scene, tx.batch, spec)
        segment, layout = segments[0], tier_hash(q)
    else:
        segment = Segment.from_packet(tx.clean.tiers, tx.clean.counts, 1)
        fields, layout, step = archive['fields'], None, None
        if not tx.clean.tiers.eq(1).all():
            raise ValueError('全 q1 布局异常')
    packet = tx.clean
    draws = spec['attribute_draws']
    prev = read(args.baseline/scene.name/'complete.json')
    if (prev['views'] != list(spec['views']) or prev['draws'] != list(draws)
            or prev['fields'] != fields or prev['uses'] != sum(fields.values())
            or prev['tier_sha256'] != layout or len(segment.rows) != len(packet.received)):
        raise ValueError('布局、验证视角、试次或交付开销与原回放不同')
    obs = torch.stack([tx.draw(attr, seed).received for seed in draws])
    key = packet_digest(packet.received, obs-packet.received, rx)
    z = packet.received[:, :WIDTH]
    noise = obs[:, :, :WIDTH]-z
    groups = segment.groups(LOCAL)
    clean, signals, audit, frame, sent = power_signals(
        model, z, noise, float(rx.power)*.5, segment, args.eval_chunk, calibrated, extra_ratios=EXTRA)
    del clean, frame, sent, signals['matched']
    views = real_views(scene, spec['views'], args.device)
    # 接收器保持有噪声时的条件，固定坐标及其估计，仅在参照图中去掉属性信道噪声。
    ref = decoded_scene(attr, packet, rx, args.eval_chunk)
    views = [(c, s, p, render(ref, c, scene.degree, scene.record['white_background']).cpu())
             for c, s, p in views]
    del ref
    if mixed:
        views = [(c, *(x.to(z.device) for x in refs)) for c, *refs in views]
    bundle = Delivery(scene, tx, rx, views, noise, key)

    def measure(waves, observations, label):
        result = {}
        names = list(waves)
        if mixed:
            for k, x in waves.items():
                result[k] = render_mixed(attr, scene, packet, rx, observations, views, args.eval_chunk, x)
                print(scene.name, label, k, flush=True)
        else:
            for i in range(0, len(names), 4):
                part = {k: waves[k] for k in names[i:i+4]}
                result.update(render_paths(attr, bundle, part, args.eval_chunk))
                print(scene.name, label, *part, flush=True)
        return dict(mse=result, scores=scores(result))

    scan = measure(signals, obs, 'scan')
    scan.update(scene=scene.name, views=spec['views'], draws=draws, references=list(REFS),
                fields=fields, uses=sum(fields.values()), tier_sha256=layout, mixed_step=step,
                packet_hash=key, same_packet=prev['packet_hash'] == key, audit=audit,
                noise_power=float(rx.power), points=len(groups), groups=int(groups[-1])+1)
    common = set(signals).intersection(prev['mse']['awgn'])
    def deviation(k):
        x = torch.tensor(scan['mse'][k], dtype=torch.float64)[..., :2]
        y = torch.tensor(prev['mse']['awgn'][k], dtype=torch.float64)
        return float((10*(x/y).log10()).abs().max())
    scan['historical_peak_db'] = {k: deviation(k) for k in sorted(common)}
    write(out/'scan.json', scan)
    print(scene.name, 'photo', {k: round(v['photo']['db'], 5) for k, v in scan['scores'].items()}, flush=True)
    scan['response'] = response(attr, scene, tx, rx, spec, [v[0] for v in views], groups, signals, obs,
                                min(args.eval_chunk, 24 if mixed else 128))
    if not mixed:
        prev_ratio = prev['audit']['validation']['noise_ratio']
        scan['historical_point_ratio_diff'] = {k: scan['response']['ratio'][k]['point']-prev_ratio[k]
                                               for k in sorted(common) if k in prev_ratio}
    write(out/'scan.json', scan)
    signals = {k: signals[k] for k in PAIRED}
    restored = []
    rows = torch.arange(len(groups), device=z.device)
    for seed in SEEDS:
        pair = dict(seed=seed)
        for mode in ('group', 'point'):
            index = trial_indices(groups, len(draws), mode, seed)
            shuffled = {k: x[index, rows] for k, x in signals.items()}
            # 混档点的增强符号必须与基础段来自同一次观测。
            pair[mode] = measure(shuffled, obs[index, rows] if mixed else obs, f'{mode} {seed}')
            del shuffled, index
        restored.append(pair)
        scan.update(regrouped=restored, differences=compare(scan['scores'], restored),
                    peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20)
        write(out/'progress.json', scan)
        print(scene.name, seed, {k: round(v['photo']['point_minus_group'], 6)
                                 for k, v in scan['differences'].items()}, flush=True)
    write(out/'complete.json', scan)


def run(args):
    mixed = args.mixed_checkpoint is not None
    if mixed != (args.reference is not None) or (mixed and args.scene not in TRAIN) or args.eval_chunk < 1:
        raise ValueError('检查混档需要 B80 布局和全三档权重，批量必须为正')
    ck = load(args.checkpoint)
    p = ck['plan']
    prior = read(args.baseline/args.scene/'plan.json')
    hashes = check_source(args, tuple(dict.fromkeys((*TRAIN, args.scene))))
    match = dict(checkpoint=digest(args.checkpoint), scene=args.scene, layout='b80' if mixed else 'q1',
                 training=p, mixed_checkpoint=digest(args.mixed_checkpoint) if mixed else None,
                 training_ratio=ck['training_ratio'])
    if (p['version'] != VERSION or p['steps'] != ck['step'] or p['snr_db'] != SNR
            or p['local'] != LOCAL or p['relative_amplitude'] != RATIO
            or any(hashes[k] != v for k, v in p['hashes'].items())
            or any(prior[k] != v for k, v in match.items())):
        raise ValueError('模型、倍率或评测归档与原实验不匹配')
    torch.manual_seed(p['seed'])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = MeanPowerDirection(torch.eye(WIDTH))
    model.load_state_dict(ck['model'])
    model.to(args.device).eval().requires_grad_(False)
    out = args.out/args.scene
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(match, version='mean_power_diagnosis_v1', eval_chunk=args.eval_chunk,
                baseline=str(args.baseline.resolve()), mean_ratio=RATIO,
                ratios=dict(EXTRA, fixed_ratio=RATIO, uniform_ratio=ck['training_ratio']),
                regroup_seeds=list(SEEDS), regroup_arms=list(PAIRED),
                reference='固定坐标收包与接收噪声条件，仅去除属性噪声',
                protocol='沿用原交付的复信道使用次数，已知块长和正档顺序。给出真实倍率及试次重排仅作离线诊断')
    if (out/'plan.json').exists() and read(out/'plan.json') != plan:
        raise ValueError('回放目录已被其他计划使用')
    write(out/'plan.json', plan)
    for data in frozen_deliveries(args, hashes, names=(args.scene,)):
        evaluate(args, model, ck['training_ratio'], out, *data)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--mixed-checkpoint', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--scene', choices=NAMES, required=True)
    parser.add_argument('--eval-chunk', type=int, default=144)
    with stable_rasterization(512*2**20):
        run(parser.parse_args())
