"""固定功率和末步权重，比较增强层选中方向对独立图像雅可比的覆盖率。"""
import argparse
import json
from pathlib import Path

import torch

from .block_direction import RATIO, Segment
from .coordinated_direction import FIXED
from .independent_direction import LOCAL, pad_blocks
from .mean_direction_model import grouped
from .mean_power import gain_map
from .online_geometry_training import read, write
from .progressive_power import dense_segment, prefix_cue, section
from .progressive_power_cache import frozen_prefix


def gram_parts(g, live):
    """按实际组内行数做正交分解。g 的同一列对应整幅图上同一份随机投影。"""
    group = g.unflatten(1, (-1, LOCAL))
    mask = live.unflatten(1, (-1, LOCAL))[..., None, None]
    n = mask.sum(2).clamp_min(1)
    group = group.masked_fill(~mask, 0)
    mean = group.sum(2)/n
    centered = (group-mean.unsqueeze(2)).masked_fill(~mask, 0).flatten(2, 3)
    return n*(mean.mT @ mean), centered.mT @ centered


def mass(gram):
    return gram.diagonal(dim1=-1, dim2=-2).sum(-1)


def captured(gram, axes):
    return ((gram @ axes)*axes).sum((-2, -1))


def peer_capture(gram, axes, valid):
    """精确计算互换两个不同组的方向后的期望覆盖量。组内只有一个点时没有差异。"""
    u = axes[valid]
    if len(u) < 2:
        raise ValueError('至少需要两个有差异的高斯组')
    pooled = (u @ u.mT).sum(0, dtype=torch.float64)
    all_pairs = (gram.double()*pooled).sum((-2, -1))
    return (all_pairs-captured(gram, axes))/(len(u)-1)


def heldout_axes(gram, default):
    """只从另一份观测选择方向。对无响应组沿用公共方向。"""
    r = default.size(1)
    t = mass(gram)
    valid = t > 0
    axes = default.expand(*gram.shape[:-2], -1, -1).clone()
    if valid.any():
        scale = t[valid][:, None, None]
        axes[valid] = torch.linalg.eigh((gram[valid]/scale).double()).eigenvectors[..., -r:].to(gram)
    return axes


def ideal_cost(mean, difference, common, axes, scale):
    """已知真实逆变换时，单位方差白噪声引起的一阶渲染误差，含逐块功率归一。"""
    value = mass(mean)+mass(difference)
    value -= (1-RATIO**-2)*captured(mean, common)
    value -= (1-FIXED**-2)*captured(difference, axes)
    return value*scale.square()[:, None]


def projected_error(g, error):
    projected = (g @ error.unsqueeze(-1)).squeeze(-1)
    return projected.unflatten(1, (-1, LOCAL)).sum(2).square().sum(-1)


def transport(model, wave, live, cue, variance, *, chosen=None):
    x, mu, n = grouped(wave, live)
    if chosen is None:
        chosen = model.axes(model.shared(), model.choose(cue, mu, n, variance))
    restored, scale = gain_map(x, mu, n, live, model.basis[:, :model.rank], chosen,
                               torch.full_like(n, FIXED), variance)
    return restored, chosen, scale


def fold_data(raw, fold, model, seg, live):
    stage = model.stage
    jac, check = pad_blocks(fold['jacobian'][seg.rows, :, section(stage)], seg.counts[seg.counts > 0])
    if not torch.equal(check, live):
        raise ValueError('探针和增强层有效行不匹配')
    observed, _ = dense_segment(fold['observation'], seg, stage)
    decoded, _ = dense_segment(fold['recovered'], seg, stage)
    cue = prefix_cue(fold['observation'], seg, stage, live)
    actual, directions, _ = transport(model, observed, live, cue, raw['variance'])
    if not torch.allclose(actual, decoded, atol=4.e-5, rtol=3.e-5):
        raise ValueError('离线收包无法复现实测逆变换')
    mean, diff = gram_parts(jac, live)
    return dict(j=jac, mean=mean, diff=diff, observed=observed, rx=directions, decoded=decoded)


def one_fold(model, x, tx, scale, live, sent, variance, test, other):
    """方向以当前视角打分，受噪误差用另一份独立噪声回放，避免同一扰动兼作测尺。"""
    rank = model.rank
    common = model.basis[:, :rank]
    shared = model.shared()[:, :rank]
    mean, diff = test['mean'], test['diff']
    valid = live.unflatten(1, (-1, LOCAL)).sum(-1) > 1
    cross = heldout_axes(other['diff'], shared)
    energy = mass(diff)
    total = mass(mean)+energy
    record = dict(total=total, diff=energy, active=valid, mean=mass(mean),
                  mean_kept=captured(mean, common), shared=captured(diff, shared),
                  initial=captured(diff, common), chosen=captured(diff, tx),
                  receiver=captured(diff, test['rx']), crossfit=captured(diff, cross),
                  seen=energy*(mass(other['diff']) > 0), peer=peer_capture(diff, tx, valid))
    for label, frame in [('chosen', tx), ('initial', common), ('shared', shared), ('crossfit', cross)]:
        if label == 'chosen':
            s = scale
        else:
            _, _, s = transport(model, x, live, None, None, chosen=frame)
        record['ideal_'+label] = ideal_cost(mean, diff, common, frame, s)
        # 归一化前的降噪量与归一化后真正留下的降噪量分开统计。
        record['before_'+label] = record['ideal_'+label]/s.square()[:, None]
    # 仅在本地分析中将发送方向或缩放真值交给接收端。真实链路的接收器照常独立推断。
    obs = other['observed']
    matched, _, estimated = transport(model, obs, live, None, variance, chosen=tx)
    exact = matched*(scale/estimated)[:, None, None]
    for label, error in [('base', obs-sent), ('exact', exact-x), ('known_axes', matched-x),
                         ('actual', other['decoded']-x)]:
        record['error_'+label] = projected_error(test['j'], error)
    return {k: v.double().sum(1) for k, v in record.items()}


def summarize(stats):
    s = {k: float(v.sum()) for k, v in stats.items()}
    if not all(torch.isfinite(v).all() for v in stats.values()) or min(
            s['diff'], s['mean'], s['error_base']) <= 0:
        raise ValueError('采样没有有效的增强段响应')
    return dict(coverage={k: s[k]/s['diff'] for k in
                          ('initial', 'shared', 'chosen', 'receiver', 'peer', 'crossfit', 'seen')},
                mean_share=s['mean']/s['total'], mean_coverage=s['mean_kept']/s['mean'],
                groups=int(s['active']), ideal={k[6:]: v/s['total'] for k, v in s.items()
                                              if k.startswith('ideal_')},
                before={k[7:]: v/s['total'] for k, v in s.items() if k.startswith('before_')},
                replay={k[6:]: v/s['error_base'] for k, v in s.items() if k.startswith('error_')},
                effective_blocks=float(stats['diff'].sum().square()/stats['diff'].square().sum()))


@torch.no_grad()
def measure(raw, folds, model):
    if len(folds) != 2 or folds[0]['draw'] == folds[1]['draw'] or set(
            folds[0]['views']).intersection(folds[1]['views']):
        raise ValueError('交叉检查要求不同的噪声和视角')
    stage = model.stage
    seg = Segment.from_packet(raw['tiers'], raw['counts'], stage)
    clean, live = dense_segment(raw['clean'], seg, stage)
    sent, _ = dense_segment(raw['sent'], seg, stage)
    tx_cue = prefix_cue(raw['sent'], seg, stage, live)
    wave, tx, scale = transport(model, clean, live, tx_cue, None)
    if not torch.allclose(wave, sent, atol=4.e-5, rtol=3.e-5):
        raise ValueError('离线发送无法复现实际波形')
    a, b = [fold_data(raw, roll, model, seg, live) for roll in folds]
    pairs = [one_fold(model, clean, tx, scale, live, sent, raw['variance'], x, y)
             for x, y in ((a, b), (b, a))]
    pooled = {k: (pairs[0][k]+pairs[1][k])*.5 for k in pairs[0]}
    return dict(pooled=summarize(pooled), folds=[summarize(v) for v in pairs])


@torch.no_grad()
def top_response_blocks(values):
    """用另一半视角选出最敏感的十分之一交付块，再在本半视角统计其占比与损失。"""
    a, b = values
    size = max(1, a.size(1)//10)
    top = sum(test[:, ref[0].topk(size).indices].sum(1) for test, ref in ((a, b), (b, a)))
    all_blocks = (a+b).sum(1)
    rest = all_blocks-top
    if not top[0] > 0 or not rest[0] > 0:
        return None
    return dict(blocks=size, share=float(top[0]/all_blocks[0]),
                top_cost=float(top[1]/top[0]), rest_cost=float(rest[1]/rest[0]),
                top_initial=float(top[2]/top[0]), rest_initial=float(rest[2]/rest[0]))


@torch.no_grad()
def point_weighting(raw, folds, model):
    """对末段同一份渲染导数，分开核算原幅度和训练采用的逐点归一口径。"""
    stage = model.stage
    seg = Segment.from_packet(raw['tiers'], raw['counts'], stage)
    x, live = dense_segment(raw['clean'], seg, stage)
    cue = prefix_cue(raw['sent'], seg, stage, live)
    _, axes, scale = transport(model, x, live, cue, None)
    common = model.basis[:, :model.rank]
    _, _, initial_scale = transport(model, x, live, None, None, chosen=common)
    # 归一分母包括前档，和 compile_response 使用相同的定义。
    trace = sum(torch.linalg.vector_norm(f['jacobian'], dim=(1, 2), dtype=torch.float64).square()
                for f in folds)
    inv = torch.where(trace > 0, trace.rsqrt(), 0.)
    results = {}
    for label in ('raw', 'point_normalized'):
        values = []
        for f in folds:
            g = f['jacobian'][seg.rows, :, section(stage)]
            if label == 'point_normalized':
                g = (g.double()*inv[seg.rows, None, None]).float()
            padded, _ = pad_blocks(g, seg.counts[seg.counts > 0])
            mean, diff = gram_parts(padded, live)
            values.append(torch.stack([mass(mean)+mass(diff),
                                       ideal_cost(mean, diff, common, axes, scale),
                                       ideal_cost(mean, diff, common, common, initial_scale)
                                       ]).sum(-1, dtype=torch.float64))
        total, chosen, initial = sum(values)
        if not total.sum() > 0:
            raise ValueError('没有有效的增强段导数')
        results[label] = dict(chosen=float(chosen.sum()/total.sum()),
                              initial=float(initial.sum()/total.sum()),
                              win_fraction=float((chosen[total > 0] < total[total > 0]).double().mean()))
        if label == 'raw':
            results['top_response'] = top_response_blocks(values)
    return results


def audit(out, folder):
    plan = read(folder/'complete.json')['plan']
    models, hashes = frozen_prefix(out, plan['base'], plan['stage'], 'cpu', coordinated=True)

    def load(name):
        return torch.load(folder/name, weights_only=True, map_location='cpu', mmap=True)

    raw = load('blocks.pt')
    folds = [load(f'fold_{i}.pt') for i in range(2)]
    if (hashes != plan['prefix'] or json.loads(json.dumps(raw['plan'])) != plan
            or [[v['draw'], v['views']] for v in folds] != plan['folds']):
        raise ValueError('权重或采样计划不匹配')
    result = {f'q{m.stage}': measure(raw, folds, m) for m in models[1:]}
    weighting = point_weighting(raw, folds, models[-1])
    write(folder/'directions.json', dict(plan=plan, results=result, terminal_weighting=weighting))
    for stage, record in result.items():
        print(plan['scene'], plan['stage'], plan['layout'], stage, record['pooled'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='冻结的 G2 方向协调组目录')
    parser.add_argument('--folder', type=Path, required=True, help='enhancement_probe 保存的一份采样目录')
    args = parser.parse_args()
    # 小矩阵逐组特征分解时，多线程同步开销大于单次运算。
    torch.set_num_threads(1)
    audit(args.out, args.folder)
