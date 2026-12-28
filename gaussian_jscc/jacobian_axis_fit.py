"""按场景拟合分层与跨档保护方向。验证视角只用于打分，整段联合仅做谱诊断。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import torch

from .block_direction import RATIO
from .independent_direction import pad_blocks
from .jacobian_axis import (
    capture, cost_terms, energy_parts, evaluate_terms, leading, local_energy_axes,
    net_choice, normalize_endpoints, spectrum_pair, trace)
from .jacobian_axis_probe import VERSION, fingerprint
from .online_geometry_training import digest, read, write
from .progressive_power import STAGES, TRAIN, section
from .progressive_power_cache import frozen_prefix
from .value_experiment import save


def check_plans(plans):
    master = plans[3]
    for k, p in plans.items():
        fields = ('scene', 'ply', 'training_views', 'training_draws', 'views', 'draws', 'blocks',
                  'ids', 'probes', 'geometry_draw', 'fit_geometry', 'snr_db', 'geometry')
        if (p['check'] != VERSION or p['stage'] != k or p['layout'] != 'uniform'
                or any(p[key] != master[key] for key in fields)
                or any(p[key] != master[key][:k] for key in ('base', 'prefix', 'hashes'))
                or set(p['training_views']) & set(p['views']) or set(p['training_draws']) & set(p['draws'])):
            raise ValueError(f'q{k} 的分段、收包、权重或相机不匹配')


def summarize_joint(totals, check):
    result = {}
    for split, denom in [('fit', 'fit_total'), ('test', 'test_visible')]:
        result[split] = {key: totals[f'{key}_{split}']/totals[denom] for key in ('fixed', 'flex', 'joint')}
    result.update(visible_share=totals['test_visible']/totals['test_total'],
                  flexible_ranks=[totals[f'flex_rank_{k}']/totals['fit_total'] for k in STAGES],
                  cross_segment_mass=totals['mix_fit']/totals['joint_fit'])
    for k in ('cross', 'cross_block'):
        moment = check[k]
        d = moment.diag().clamp_min(1.e-100)
        result[k] = dict(second_moment=moment.tolist(),
                         cosine=(moment/torch.outer(d, d).sqrt()).tolist(),
                         interaction=float(moment.sum()/d.sum()-1))
    return result


def segment_stats(stats, label, matrix, mean, energy, ratio, axes):
    captured = capture(matrix, axes).sum()
    terms = cost_terms(matrix, mean, energy, ratio)
    scale2, noise = evaluate_terms(terms, axes)
    e, _, gram = energy
    protected = capture(gram, axes)
    moved = (protected*(ratio.squeeze(-1).square()/scale2[:, None]-1)).sum()
    stats[label] = torch.stack((captured, trace(matrix).sum(), (scale2*noise).sum(),
                                trace(matrix).sum()+mean[..., 0].sum(), moved, e.sum()))


def summary(stats):
    c, t, cost, base, moved, e = stats
    if min(t, base, e) <= 0:
        raise ValueError('没有有效渲染响应或能量')
    return dict(coverage=c/t, normalized_noise=cost/base, moved=moved/e)


def train_frames(grams, means, weights, energy, ratio, original):
    axes = {'network': original}
    for target, m in grams.items():
        axes[f'q{target}'] = leading(m, original)
    joint, dc = normalize_endpoints(list(grams.values()), list(means.values()), weights)
    axes['pool'] = leading(joint, original) if len(grams) > 1 else axes[f'q{next(iter(grams))}']
    axes['energy'], path = local_energy_axes(joint, dc, energy, ratio, axes['pool'])
    return axes, path


def materialize(root, scene, workers=6, blocks=32):
    start = time.monotonic()
    torch.set_num_threads(1)
    folders = {k: root/'probe'/scene/f'q{k}' for k in STAGES}
    plans = {k: read(d/'complete.json') for k, d in folders.items()}
    check_plans(plans)
    output = root/'fit'/scene
    output.mkdir(exist_ok=True, parents=True)
    master = plans[3]
    if master['scene'] != scene:
        raise ValueError('场景顺序不符')
    bank, hashes = frozen_prefix(root/'partial', master['base'], 3, 'cpu', coordinated=True, partial=True)
    if hashes != master['prefix']:
        raise ValueError('保护参数变化')

    def opened(split):
        return {k: torch.load(f/(split+'.pt'), weights_only=True, map_location='cpu', mmap=True)
                for k, f in folders.items()}

    fit, test, source = map(opened, ('fit', 'test', 'clean'))
    raw = source[3]
    counts = raw['counts']
    if (any(not torch.equal(p['counts'], counts) for p in source.values()) or
            any(fingerprint(raw['code'][:, section(k)]) != master['hashes'][k-1] for k in STAGES)):
        raise ValueError('码字或物理块数量不匹配')
    offsets = [0]+counts.cumsum(0).tolist()
    n = len(counts)
    # 只从校准响应计算场景级归一因子。不同终点对当前段的响应等权。
    weights = {}
    for k in STAGES:
        sl = section(k)
        weights[k] = [float(trace(fit[t]['gram'][..., sl, sl]).sum(dtype=torch.float64)+
                            fit[t]['mean'][..., k-1, 0].sum(dtype=torch.float64)) for t in range(k, 4)]
    print(scene, 'normalizers', weights, 'workers', workers, flush=True)
    frames = {k: {} for k in STAGES}

    @torch.no_grad()
    def one(first):
        torch.set_num_threads(1)
        end = min(first+blocks, n)
        ids = slice(first, end)
        x, live = pad_blocks(raw['code'][offsets[first]:offsets[end]], counts[ids])
        wires = []
        output, history, stats = {}, {}, {}
        for k, layer in enumerate(bank, 1):
            sl = section(k)
            original = x[..., sl]
            sent, frame, ratio = net_choice(layer, original, live, torch.cat(wires, -1) if wires else None)
            wires.append(sent)
            common = layer.basis[:, :layer.rank]
            energy = energy_parts(original.double(), live, common.double())
            mats = {t: fit[t]['gram'][ids, ..., sl, sl].double() for t in range(k, 4)}
            mean = {t: fit[t]['mean'][ids, ..., k-1, :].double() for t in mats}
            variants, path = train_frames(mats, mean, weights[k], energy, ratio.double(), frame.double())
            history[k] = path
            for t in mats:
                matrix = test[t]['gram'][ids, ..., sl, sl].double()
                mu = test[t]['mean'][ids, ..., k-1, :].double()
                for label, u in variants.items():
                    segment_stats(stats, f'q{k}_at_q{t}/{label}', matrix, mu, energy, ratio.double(), u)
            output[k] = {label: u.float() for label, u in variants.items()}
            output[k]['ratio'] = ratio
        spectrum = spectrum_pair(fit[3]['gram'][ids].double(), test[3]['gram'][ids].double())
        return ids, output, stats, history, spectrum

    total, paths, joint = {}, {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (ids, data, stats, history, spectrum) in enumerate(pool.map(one, range(0, n, blocks))):
            for k, variant in data.items():
                for label, tensor in variant.items():
                    if label not in frames[k]:
                        frames[k][label] = tensor.new_empty(n, *tensor.shape[1:])
                    frames[k][label][ids] = tensor
            for dest, row in ((total, stats), (paths, history), (joint, spectrum)):
                for key, value in row.items():
                    dest[key] = dest.get(key, 0)+value
            if i % 16 == 0:
                print(scene, ids.stop, '/', n, 'blocks', round(time.monotonic()-start, 1), 's', flush=True)
    report = dict(check=VERSION, scene=scene, plans=plans, weights=weights,
                  axes={key: summary(v.tolist()) for key, v in total.items()},
                  energy_objectives={k: v.tolist() for k, v in paths.items()},
                  joint=summarize_joint({k: float(v) for k, v in joint.items()}, test[3]),
                  interpretation='本段 4/8/12 轴。整段 24 轴只做局部谱比较。cross 是独立噪声交叉投影的二阶矩。')
    for k, v in frames.items():
        if not all(torch.isfinite(t).all() for t in v.values()):
            raise FloatingPointError('非有限保护参数')
    save(output/'frames.pt', frames)
    report.update(sha256=digest(output/'frames.pt'), workers=workers, chunk=blocks, seconds=time.monotonic()-start)
    write(output/'complete.json', report)
    print(scene, 'fitted', report['joint'], round(report['seconds'], 1), 's', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('scene', choices=TRAIN)
    args = parser.parse_args()
    materialize(args.results, args.scene)
