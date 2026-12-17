"""按接收端保留的点序评估共享中心、邻居及交叉渲染。"""
from statistics import mean

import numpy as np
import torch

from .data import Geometry
from .sibling_geometry import BLOCK


def center_errors(predicted, target):
    """以 XYZ16 格距记录各轴绝对误差，另数任一轴偏移超过一格的中心。"""
    error = (predicted-target).abs()*65535.
    if not error.isfinite().all():
        raise FloatingPointError('中心估计出现非有限值')
    p95, p99, p999 = error.quantile(error.new_tensor([.95, .99, .999])).tolist()
    return dict(mean=float(error.mean()), p95=p95, p99=p99, p999=p999,
                centers=len(error), over_one_cell=int((error.amax(-1) > 1).sum()),
                over_one_fraction=float((error.amax(-1) > 1).float().mean()))


def edge_counts(reference, candidate, tiers):
    """统计有向邻居集合中丢失的边。忽略自身、填充和相同邻居的排名改变。"""
    ids, valid = reference
    new, live = candidate
    hit = ((ids[..., None] == new[:, :, None, :]) & live[:, :, None, :]).any(-1)
    donor = tiers.gather(1, ids.flatten(1)).view_as(ids)
    across = valid & (tiers[..., None] != donor)
    lost = valid & ~hit
    return torch.stack([valid.sum(), lost.sum(), across.sum(), (lost & across).sum(),
                        valid.any(-1).sum(), lost.any(-1).sum()])


def rates(counts):
    edges, lost, across, missing, points, changed = counts.tolist()
    return dict(edges=edges, missing=lost, cross_tier_edges=across, cross_tier_missing=missing,
                points_with_neighbors=points, changed_points=changed,
                edge_change=lost/edges if edges else None,
                cross_tier_change=missing/across if across else None,
                set_change=changed/points if points else None)


@torch.no_grad()
def graph_changes(search, geom, packet, rx, units):
    """和同一压缩点序下的 XYZ16 图、原始接收图分别比较。真值仅参与离线诊断。"""
    device = rx.unit.device
    received_geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    spans = (geom.span.to(device), received_geom.span.to(device))
    slots = torch.arange(BLOCK, device=device)
    totals = {name: torch.zeros(2, 6, device=device, dtype=torch.long) for name in units}
    offsets = np.r_[0, np.cumsum(packet.counts)]
    # 复用接收端的邻居查询，固定第一槽为自身。块内行号在各个分支中相同。
    def graph(xyz, span):
        search.scene_span.copy_(span)
        padded = xyz.new_zeros((*active.shape, 3))
        padded[active] = xyz
        ids, valid, _ = search.neighborhood(padded, active)
        return ids[..., 1:], valid[..., 1:]

    search.set_scene_geometry(received_geom)
    try:
        for i in range(0, len(packet.counts), 16):
            end = min(i+16, len(packet.counts))
            rows = slice(offsets[i], offsets[end])
            active = slots[None] < torch.as_tensor(packet.counts[i:end], device=device)[:, None]
            tiers = packet.tiers.new_zeros(active.shape)
            tiers[active] = packet.tiers[rows]
            exact = graph(rx.unit.new_tensor(packet.points[rows]), spans[0])
            original = graph(rx.unit[rows], spans[1])
            for name, unit in units.items():
                query = original if name == 'original' else graph(unit[rows], spans[1])
                totals[name][0] += edge_counts(exact, query, tiers)
                totals[name][1] += edge_counts(original, query, tiers)
    finally:
        search.set_scene_geometry(received_geom)
    return {name: dict(vs_xyz16=rates(t[0]), vs_original=rates(t[1])) for name, t in totals.items()}


METRICS = ('source_psnr', 'photo_psnr', 'source_ssim', 'source_mse', 'photo_mse')
ARMS = ('original', 'dense6', 'learned6')
SCORES = (*ARMS, 'position_only', 'context_only')


def summarize(rows):
    base = rows[0]
    if (len({r['draw'] for r in rows}) != len(rows) or
            any(r['tier_sha256'] != base['tier_sha256'] or r['fields'] != base['fields']
                or r['uses'] != sum(r['fields'].values()) for r in rows)):
        raise ValueError('噪声试次重复，或配对测试的点序、成本发生改变')
    scores = {arm: {metric: mean(r['scores'][arm][metric] for r in rows) for metric in METRICS}
              for arm in SCORES}
    effects = {}
    for metric in METRICS:
        a, dense, d, b, c = (scores[arm][metric] for arm in SCORES)
        effects[metric] = dict(total=d-a, grid=dense-a, learned_vs_dense=d-dense,
                               position=b-a, context=c-a, interaction=d-b-c+a)
    return dict(uses=base['uses'], fields=base['fields'], tiers=base['tiers'],
                tier_sha256=base['tier_sha256'], trials=len(rows), scores=scores, effects=effects,
                paired=[dict(draw=r['draw'], **{m: r['scores']['learned6'][m]-r['scores']['original'][m]
                                                for m in METRICS}) for r in rows],
                peak_allocated_mib=max(r['peak_allocated_mib'] for r in rows))
