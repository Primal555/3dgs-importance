"""固定已学公共基，比较增强层四维子空间与角度约束对保护效率的影响。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time

import torch

from .independent_direction import pad_blocks
from .jacobian_axis import cost_terms, energy_parts, evaluate_terms, normalize_endpoints, trace
from .jacobian_axis_fit import check_plans, segment_stats, summary
from .jacobian_axis_probe import fingerprint
from .online_geometry_training import digest, read, write
from .progressive_power import TRAIN, section
from .progressive_power_cache import frozen_prefix
from .value_experiment import save


def cap_axis(score, angle):
    """在四维单位球面上最大化二次型，第一维至少为 cos(angle)。输入为双精度。"""
    if angle not in (30, 60, 90):
        raise ValueError('角度必须是 30、60 或 90 度')
    shape = score.shape[:-2]
    h = score.reshape(-1, 4, 4)
    h = h/h.abs().amax((-2, -1), keepdim=True).clamp_min(1.e-100)
    top = torch.linalg.eigh(h).eigenvectors[..., -1]
    top = torch.where(top[:, :1] < 0, -top, top)
    if angle < 90:
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        boundary = top[:, 0] < c
        h = h[boundary]
        # 边界上求单位向量 v，使 v'Dv+2f'v 最大。乘子不小于 D 的最大特征值。
        d, q = torch.linalg.eigh(h[:, 1:, 1:])
        f = (c/s)*(q.mT @ h[:, 1:, :1]).squeeze(-1)
        gap = d[:, -1:]-d
        lo = torch.zeros_like(gap[:, :1])
        hi = f.norm(dim=-1, keepdim=True)
        for _ in range(35):
            mid = (lo+hi)*.5
            larger = (f/(gap+mid).clamp_min(1.e-100)).square().sum(-1, keepdim=True) > 1
            lo, hi = torch.where(larger, mid, lo), torch.where(larger, hi, mid)
        v = f/(gap+hi).clamp_min(1.e-100)
        # f 与最大特征空间正交时，剩余长度可沿该空间补足。
        v[:, -1] = torch.copysign((1-v[:, :-1].square().sum(-1)).clamp_min(0.).sqrt(), v[:, -1])
        top[boundary, 0] = c
        top[boundary, 1:] = s*(q @ v.unsqueeze(-1)).squeeze(-1)
    return top.reshape(*shape, 4)


def constrained(terms, base, original, valid, angle, iterations=4):
    """固定正交分组，每个组在当前代价的切线上选轴，再用整块的真实乘积决定是否接受。"""
    rank = original.size(-1)
    subspace = base.reshape(len(base), 4, rank).permute(2, 0, 1)
    a, b = evaluate_terms(terms, original)
    _, _, inc, relief = terms
    axes = original
    for _ in range(iterations):
        score = (relief-(b/a)[:, None, None, None]*inc)[valid]
        blocks = (score @ base).reshape(-1, len(base), 4, rank)
        partial = torch.einsum('rwi,nwjr->nrij', subspace, blocks)
        coeff = cap_axis(partial, angle)
        proposal = axes.clone()
        proposal[valid] = torch.einsum('rwi,nri->nwr', subspace, coeff)
        x, y = evaluate_terms(terms, proposal)
        use = (x*y < a*b) & (y >= 0)
        axes = torch.where(use[:, None, None, None], proposal, axes)
        a, b = torch.where(use, x, a), torch.where(use, y, b)
    return axes


def capacity(root, scene, workers=8, chunk=32):
    start = time.monotonic()
    torch.set_num_threads(1)
    src = root/'source'
    folder = src/'fit'/scene
    info = read(folder/'complete.json')
    check_plans({int(k): p for k, p in info['plans'].items()})
    plan = info['plans']['3']
    if plan['scene'] != scene or digest(folder/'frames.pt') != info['sha256']:
        raise ValueError('来源场景或校准方向不符')
    bank, hashes = frozen_prefix(src/'partial', plan['base'], 3, 'cpu', coordinated=True, partial=True)
    if hashes != plan['prefix']:
        raise ValueError('来源权重变化')
    bases = {k: bank[k-1].shared().detach().double() for k in (2, 3)}

    def load(path):
        return torch.load(path, weights_only=True, map_location='cpu', mmap=True)

    old = load(folder/'frames.pt')
    frames = {k: {name: x for name, x in data.items() if name in ('ratio', 'network', 'energy')}
              for k, data in old.items()}
    probe = src/'probe'/scene
    raw = load(probe/'q3'/'clean.pt')
    if [fingerprint(raw['code'][:, section(k)]) for k in (1, 2, 3)] != plan['hashes']:
        raise ValueError('码字不匹配')
    counts = raw['counts']
    offsets = [0]+counts.cumsum(0).tolist()
    data = {t: {key: load(probe/f'q{t}'/f'{key}.pt') for key in ('fit', 'test')} for t in (2, 3)}

    @torch.no_grad()
    def one(first):
        end = min(first+chunk, len(counts))
        ids = slice(first, end)
        x, live = pad_blocks(raw['code'][offsets[first]:offsets[end]], counts[ids])
        stats = {}
        for k in (2, 3):
            sl = section(k)
            layer = bank[k-1]
            energy = energy_parts(x[..., sl].double(), live, layer.basis[:, :layer.rank].double())
            ratio = frames[k]['ratio'][ids].double()
            targets = range(k, 4)
            g, m = normalize_endpoints(
                [data[t]['fit']['gram'][ids, ..., sl, sl].double() for t in targets],
                [data[t]['fit']['mean'][ids, ..., k-1, :].double() for t in targets], info['weights'][str(k)])
            terms = cost_terms(g, m, energy, ratio)
            u = frames[k]['network'][ids].double()
            for angle in (30, 60, 90):
                u = constrained(terms, bases[k], u, trace(g) > 0, angle)
                frames[k][f'cap{angle}'][ids] = u.float()
            for t in targets:
                gt = data[t]['test']['gram'][ids, ..., sl, sl].double()
                mt = data[t]['test']['mean'][ids, ..., k-1, :].double()
                for label, item in frames[k].items():
                    if label != 'ratio':
                        segment_stats(stats, f'q{k}_at_q{t}/{label}', gt, mt, energy, ratio, item[ids].double())
        return stats

    for k in (2, 3):
        for angle in (30, 60, 90):
            frames[k][f'cap{angle}'] = torch.empty_like(frames[k]['network'])
    total = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, stats in enumerate(pool.map(one, range(0, len(counts), chunk))):
            for key, value in stats.items():
                total[key] = total.get(key, 0)+value
            if i % 16 == 0:
                print(scene, i*chunk, len(counts), round(time.monotonic()-start, 2), flush=True)
    metrics = {k: summary(v.tolist()) for k, v in total.items()}
    if any(not math.isfinite(x) for m in metrics.values() for x in m.values()):
        raise FloatingPointError('方向评价非有限')
    dest = root/'fit'/scene
    dest.mkdir(exist_ok=True, parents=True)
    if dest.resolve() == folder.resolve():
        raise ValueError('需要独立的容量检查目录')
    save(dest/'frames.pt', frames)
    write(dest/'complete.json', dict(check=info['check'], scene=scene, plans=info['plans'], axes=metrics,
                                    source=info['sha256'], sha256=digest(dest/'frames.pt'),
                                    workers=workers, chunk=chunk, seconds=time.monotonic()-start))
    print(scene, {k: round(v['normalized_noise'], 5) for k, v in metrics.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('scene', choices=TRAIN)
    args = parser.parse_args()
    capacity(args.results, args.scene)
