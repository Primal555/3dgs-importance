"""整块成组换档。任取一批完整的交换组，保持全场景实发总预算。"""
from dataclasses import dataclass

import numpy as np
import torch

from .context_allocation_cost import AllocationUses
from .context_keep import original_order
from .progressive_attribute_channel import THREE_RATES
from .sibling_position_channel import RATES


POSITIVE = ('within', 'across', 'trade')
REENTRY = ('return', 'population')


@dataclass
class Moves:
    proposed: torch.Tensor
    group: torch.Tensor  # 每块属于一个交换组，未修改的块记为 -1。
    size: int

    def select(self, current, take):
        if take.shape != (self.size,) or take.dtype != torch.bool:
            raise ValueError('交换组选择不完整')
        allow = torch.cat((take, torch.tensor([False])))[self.group]
        return torch.where(allow[:, None], self.proposed, current)


def fields(scene, layout):
    return AllocationUses(scene, original_order(scene, layout), 3).fields


def verify(scene, old, new, family):
    if family in POSITIVE and not torch.equal(old > 0, new > 0):
        raise ValueError('正档交换改变了保留集合')
    if sum(fields(scene, old).values()) != sum(fields(scene, new).values()):
        raise ValueError('交换组改变了实发复信道使用次数')


def proposals(layout, valid, score, family, seed):
    """按当前排序的边界选候选。只使用发送端信息，后续由实际混档传输评估候选。"""
    if family not in POSITIVE+REENTRY or layout.shape != valid.shape or score.shape != layout.shape:
        raise ValueError('需要有效的交换类型及逐点布局')
    if layout[~valid].any() or not torch.isfinite(score[valid]).all():
        raise ValueError('候选含无效点')
    rng = np.random.default_rng(seed)
    q, valid, score = layout.numpy(), valid.numpy(), score.numpy()
    proposed = q.copy()
    group = np.full(len(q), -1, np.int64)
    bins = []
    for row in rng.permutation(len(q)):
        positions = np.flatnonzero(valid[row])
        order = positions[np.argsort(score[row, positions], kind='stable')]
        levels = q[row, order]
        bins.append((row, [order[levels == k] for k in range(4)]))
    total = 0

    def apply(*edits):
        nonlocal total
        for row, columns, new in edits:
            proposed[row, columns] = new
            group[row] = total
        total += 1

    if family in ('within', 'return'):
        for row, slots in bins:
            if family == 'within':
                possible = [(k, j) for k, j in ((1, 2), (2, 3), (1, 3))
                            if len(slots[k]) and len(slots[j])]
                if not possible:
                    continue
                low, high = possible[rng.integers(len(possible))]
                n = min(len(slots[low]), len(slots[high]), rng.integers(2, 9))
                apply((row, slots[low][-n:], high), (row, slots[high][:n], low))
            else:
                live = [k for k in (1, 2, 3) if len(slots[k])]
                if not live or not len(slots[0]):
                    continue
                low = live[0]
                high = rng.choice(live)
                n = min(len(slots[0]), len(slots[low]), len(slots[high]), rng.integers(1, 5))
                edits = [(row, slots[0][-n:], high), (row, slots[low][:n], 0)]
                if low != high:
                    edits.append((row, slots[high][:n], low))
                apply(*edits)
    elif family in ('across', 'trade'):
        # 两个不同块共用预算。每个被换走的档位至少留一个点，保持增益份数。
        for (a, x), (b, y) in zip(bins[::2], bins[1::2]):
            if family == 'across':
                options = [(k, j) for k, j in ((1, 2), (2, 3), (1, 3))
                           if min(len(x[k]), len(y[j])) >= 2 and len(x[j])]
                if options:
                    low, high = options[rng.integers(len(options))]
                    n = min(len(x[low])-1, len(y[high])-1, rng.integers(2, 9))
                    apply((a, x[low][-n:], high), (b, y[high][:n], low))
            elif rng.random() < .5:
                # 2 个 q3 降到 q2 释放的 48 次使用，恰好为 3 个 q1 升到 q2 付费。
                if len(x[2]):
                    m = min((len(x[1])-1)//3, (len(y[3])-1)//2, 3)
                    if m > 0:
                        apply((a, x[1][-3*m:], 2), (b, y[3][:2*m], 2))
            elif len(y[3]):
                m = min((len(x[2])-1)//3, (len(y[2])-1)//2, 3)
                if m > 0:
                    apply((a, x[2][:3*m], 1), (b, y[2][-2*m:], 3))
    else:
        # 保留数从 4m+1 到 4m+2 时，只增加一个底层位移，树的上层节点数不变。
        # 两块各加一个 q1 消耗 2*(8+12)=40 次使用，可用一次 q3 降到 q1 支付。
        if 2*(THREE_RATES[1]+3*(RATES[0]+2)) != THREE_RATES[3]-THREE_RATES[1]:
            raise ValueError('当前码率与增减点方案不匹配')
        grow, shrink = [], []
        for row, slots in bins:
            n = sum(map(len, slots[1:]))
            if n >= 9 and n % 4 == 1 and len(slots[0]) and len(slots[3]) >= 2:
                grow.append((row, slots))
            if n >= 10 and n % 4 == 2 and len(slots[1]) >= 3 and len(slots[3]):
                shrink.append((row, slots))
        for (a, x), (b, y) in zip(grow[::2], grow[1::2]):
            apply((a, x[0][-1], 1), (b, y[0][-1], 1), (a, x[3][0], 1))
        for (a, x), (b, y) in zip(shrink[::2], shrink[1::2]):
            apply((a, x[1][0], 0), (b, y[1][0], 0), (a, x[1][-1], 3))
    return Moves(torch.from_numpy(proposed), torch.from_numpy(group), total)


def group_index(layout, moves):
    # 两路重建的块内点序可以不同。按实收点数汇总到原块，再汇总到交换组。
    return torch.repeat_interleave(moves.group, (layout > 0).sum(1))


def combine(current, moves, deltas):
    """用多次噪声下的平均方向导数筛选提议。整包确认时另用相机和噪声。"""
    if deltas.ndim != 2 or deltas.shape[1] != moves.size or not torch.isfinite(deltas).all():
        raise ValueError('交换组需要每次噪声下的有效损失变化')
    selected = deltas.mean(0) < 0
    return moves.select(current, selected), selected
