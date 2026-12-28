"""交叉使用两组独立渲染探针。对同一组方向比较固定倍率和两档转移额度。"""
import argparse
from pathlib import Path

import torch

from .block_direction import RATIO, Segment
from .enhancement_direction_audit import captured, gram_parts, heldout_axes, mass
from .enhancement_energy import MODES, components, power_ratio
from .independent_direction import pad_blocks
from .mean_direction_model import grouped
from .online_geometry_training import read, write
from .progressive_power import dense_segment, prefix_cue, section
from .progressive_power_cache import frozen_prefix


def expected(mean, diff, common, axes, parts, fraction):
    """假设逆变换准确，计算白噪声经过逆变换后的一阶渲染误差。"""
    ratio, _ = power_ratio(parts, fraction, receiving=False)
    high, dc, rest = parts
    energy = high+dc+rest
    scale2 = 1+((RATIO**2-1)*dc+(ratio.square()-1)*high)/energy.clamp_min(1.e-30)
    baseline = mass(mean)+mass(diff)
    saved = (1-RATIO**-2)*captured(mean, common)
    saved += (1-ratio[:, None].reciprocal().square())*captured(diff, axes)
    before = baseline-saved
    after = before*scale2[:, None]
    moved = high*(ratio.square()/scale2-1)
    return torch.stack([x.sum(dtype=torch.float64) for x in
                        (baseline, before, after, moved, energy, captured(diff, axes), mass(diff))])


def report(sums):
    base, before, after, moved, energy, kept, detail = sums.tolist()
    if not torch.isfinite(sums).all() or min(base, energy, detail) <= 0:
        raise ValueError('没有有效的码字或渲染响应')
    return dict(coverage=kept/detail, before=before/base, ideal=after/base, moved_pct=100*moved/energy)


@torch.no_grad()
def audit(prior, folder):
    plan = read(folder/'complete.json')['plan']
    stage = plan['stage']
    bank, hashes = frozen_prefix(prior, plan['base'], stage, 'cpu', coordinated=True)
    model = bank[-1]

    def load(name):
        return torch.load(folder/name, weights_only=True, map_location='cpu', mmap=True)

    raw = load('blocks.pt')
    folds = [load(f'fold_{i}.pt') for i in range(2)]
    if (hashes != plan['prefix'] or [[f['draw'], f['views']] for f in folds] != plan['folds']
            or folds[0]['draw'] == folds[1]['draw'] or set(folds[0]['views']) & set(folds[1]['views'])
            or any(raw['plan'][k] != plan[k] for k in ('tier_hash', 'base', 'prefix', 'layout', 'scene'))):
        raise ValueError('权重、布局或独立噪声与视角校验失败')
    seg = Segment.from_packet(raw['tiers'], raw['counts'], stage)
    code, live = dense_segment(raw['clean'], seg, stage)
    cue = prefix_cue(raw['sent'], seg, stage, live)
    x, mu, n = grouped(code, live)
    common = model.basis[:, :model.rank]
    learned = model.axes(model.shared(), model.choose(cue, mu, n, None))
    grams = []
    for f in folds:
        g, valid = pad_blocks(f['jacobian'][seg.rows, :, section(stage)], seg.counts[seg.counts > 0])
        if not torch.equal(valid, live):
            raise ValueError('渲染响应行序错误')
        grams.append(gram_parts(g, live))
        del g
    data = {}
    for i, (mean, diff) in enumerate(grams):
        cross = heldout_axes(grams[1-i][1], model.shared()[:, :model.rank])
        for label, axes in [('learned', learned), ('crossfit', cross)]:
            parts = components(x, mu, n, live, common, axes, None)
            for name, fraction in MODES.items():
                values = expected(mean, diff, common, axes, parts, fraction)
                data.setdefault((label, name), []).append(values)
    result = {}
    for (label, name), values in data.items():
        result.setdefault(label, {})[name] = dict(pooled=report(sum(values)), folds=list(map(report, values)))
    write(folder/'energy.json', dict(plan=plan, results=result))
    for label, modes in result.items():
        print(stage, plan['scene'], plan['layout'], label,
              {k: round(v['pooled']['ideal'], 5) for k, v in modes.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--folder', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.prior, args.folder)
