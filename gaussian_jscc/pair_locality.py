"""在相同档位槽之间交换完整点对，降低坐标树的共享量程。"""

import numpy as np

from .pair_frame import BLOCK, CHUNK


def _bands(centers, counts):
    # 输入是每个点对的中心，第二、三层分别描述 4、8 个点中的两半之差。
    for width in (2, 4):
        halves = centers.reshape(len(counts), -1, 2, width // 2, 3).mean(axis=3)
        delta = halves[:, :, 0] - halves[:, :, 1]
        sizes = counts // (2 * width)
        delta[np.arange(delta.shape[1]) >= sizes[:, None]] = 0.
        # 每次交换最多改变两个节点，前三名足以找出未参与交换的最大值。
        top = np.argsort(-np.abs(delta), axis=1, kind='stable')[:, :3]
        yield width, delta, sizes, top


def _candidates(bands, counts, kinds):
    # 想严格缩小共享量程，至少要移动一个位于原极值节点下的点对。
    anchors = np.concatenate([
        (top[:, 0, :, None] * width + np.arange(width)).reshape(len(counts), -1)
        for width, _, _, top in bands
    ], axis=1)
    lane = CHUNK // 2
    rows = np.arange(len(counts))[:, None, None]
    left = anchors[:, :, None]
    right = left // lane * lane + np.arange(lane)
    limit = (counts[:, None, None] // 8) * 4
    valid = ((left < limit) & (right < limit) & (left // 2 != right // 2) &
             (kinds[rows, left] == kinds[rows, right]))
    block, a, b = np.nonzero(valid)
    i, j = anchors[block, a], right[block, a, b]
    slots = BLOCK // 2
    keys = np.unique((block * slots + np.minimum(i, j)) * slots + np.maximum(i, j))
    return keys // (slots * slots), (keys // slots) % slots, keys % slots


def _changes(bands, centers, block, i, j, cell):
    shift = centers[block, j] - centers[block, i]
    range_change = np.zeros(len(block))
    length_change = np.zeros(len(block))
    for width, delta, sizes, top in bands:
        u, v = i // width, j // width
        same = u == v
        x, y = delta[block, u], delta[block, v]
        move = shift * (2. / width)
        # 同一节点内交换左右子树的成员时，两半中心都移动。
        dx = np.where((i % width < width // 2)[:, None], move, -move)
        dy = np.where((j % width < width // 2)[:, None], -move, move)
        new_x = x + dx + dy * same[:, None]
        new_y = (y + dy) * (~same[:, None])
        length_change += (new_x**2 + new_y**2 - x**2 - y**2 * (~same[:, None])).sum(1)

        peaks = np.abs(np.take_along_axis(delta, top, axis=1))[block]
        slots = top[block]
        keep = (slots != u[:, None, None]) & (slots != v[:, None, None])
        fixed = np.maximum(cell, (peaks * keep).max(1))
        before = np.maximum(cell, peaks[:, 0])
        after = np.maximum(fixed, np.maximum(np.abs(new_x), np.abs(new_y)))
        # 一个差值以 ±1/2 作用于 2*width 个点。此项是几何风险代理，单位为场景长度的平方。
        range_change += (after**2 - before**2).sum(1) * sizes[block] * (width / 2)
    return range_change, length_change


def compact_order(points, counts, tiers, span):
    """返回相对于 source_order 的发送行号。档位序列、原点对、块和 32 点分段不变。"""
    points = np.asarray(points, dtype=np.float64)
    counts, tiers = np.asarray(counts), np.asarray(tiers)
    span = np.asarray(span, dtype=np.float64)
    if (counts.ndim != 1 or counts.dtype.kind not in 'iu' or
            np.any((counts < 1) | (counts > BLOCK)) or counts.sum() != len(points) or
            points.shape != (len(points), 3) or tiers.shape != (len(points),) or
            tiers.dtype.kind not in 'iu' or np.any((tiers < 1) | (tiers > 3)) or
            span.shape != (3,) or not np.all(span > 0) or not np.isfinite(span).all() or
            not np.isfinite(points).all()):
        raise ValueError('需要有效块长、三维坐标、场景跨度和已交付点的档位')
    counts = counts.astype(np.int64)
    off = counts.cumsum() - counts
    xyz = points * span
    order = np.arange(len(points))
    eps = np.finfo(np.float64).eps * np.dot(span, span)
    # 每轮每块只接受一次交换。余下的 1、2、4 点尾组保留原位。
    for start in range(0, len(counts), 256):
        active = np.arange(start, min(start + 256, len(counts)))
        active = active[counts[active] >= 8]
        for _ in range(12):
            if not len(active):
                break
            n = counts[active]
            offsets = np.minimum(2 * np.arange(BLOCK // 2), n[:, None] - 2)
            ids = order[off[active, None] + offsets]
            centers = (xyz[ids] + xyz[ids + 1]) * .5
            bands = list(_bands(centers, n))
            r, i, j = _candidates(bands, n, tiers[ids] * 4 + tiers[ids + 1])
            if not len(r):
                break
            risk, length = _changes(bands, centers, r, i, j, span / 65535.)
            valid = np.flatnonzero((risk < -eps) & (length <= 0.))
            if not len(valid):
                break
            ranked = valid[np.lexsort((length[valid], risk[valid], r[valid]))]
            wins = ranked[np.r_[True, np.diff(r[ranked]) != 0]]
            active = active[r[wins]]
            a, b = off[active] + 2*i[wins], off[active] + 2*j[wins]
            for k in (0, 1):
                order[a+k], order[b+k] = order[b+k], order[a+k]
    return order


def check_order(order, counts, tiers):
    """验证仅在同一分段内交换档位组合相同的完整点对。"""
    order = np.asarray(order)
    rows = np.arange(len(tiers))
    if order.dtype.kind not in 'iu' or not np.array_equal(np.sort(order), rows):
        raise ValueError('发送顺序必须恰好包含每个保留点一次')
    counts = np.asarray(counts, dtype=np.int64)
    starts = np.repeat(counts.cumsum() - counts, counts)
    pos = rows - starts
    if (not np.array_equal(starts[order], starts) or
            not np.array_equal(pos[order] // CHUNK, pos // CHUNK) or
            not np.array_equal(tiers[order], tiers)):
        raise ValueError('发送顺序改变了块、分段或档位序列')
    tail = pos >= np.repeat(counts // 8 * 8, counts)
    left = rows[~tail & (pos % 2 == 0)]
    if (not np.array_equal(order[tail], rows[tail]) or np.any(pos[order[left]] % 2) or
            np.any(order[left] + 1 != order[left + 1])):
        raise ValueError('发送顺序拆分了点对或移动了尾组')
