"""在全场景中分配 q1、q2、q3 的增量，逐一计算真实坐标树和增益开销。"""
from dataclasses import replace

import numpy as np
import torch

from .context_allocation_cost import _block_terms, _geometry
from .context_keep import scores
from .progressive_attribute_channel import THREE_RATES
from .sibling_geometry import BLOCK


def prefix_uses(blocks):
    """加入排名前 k 的点。保持原 Morton 块，奇数尾组和上层树随 k 重算。"""
    # 先按原块稳定分组，求每个点入选前同块已入选的点数。
    order = np.argsort(blocks, kind='stable')
    grouped = blocks[order]
    index = np.arange(len(order))
    before = np.empty_like(index)
    before[order] = index - np.maximum.accumulate(np.where(np.r_[True, np.diff(grouped) != 0], index, 0))
    if before.max() >= BLOCK:
        raise ValueError('原块大小超出编解码器容量')
    increments = np.diff(_block_terms(np.arange(BLOCK+1)), axis=0)
    terms = np.zeros((len(blocks)+1, increments.shape[1]), dtype=np.int64)
    np.cumsum(increments[before], axis=0, out=terms[1:])
    # 一个块第一次出现该档前缀时，增加一份三轮保护的增益。
    gains = np.r_[0, (before == 0).cumsum()*6]
    geometry = np.zeros(len(terms), dtype=np.int64)
    for i in range(0, len(terms), 65536):
        geometry[i:i+65536] = sum(_geometry(terms[i:i+65536]).values())
    return geometry, gains


class SceneBudget:
    """三个降序前缀长度分别为保留数、至少 q2 的点数和 q3 点数。"""
    def __init__(self, priority, valid):
        if (priority.shape != valid.shape or valid.ndim != 2 or valid.shape[1] != BLOCK
                or valid.dtype != torch.bool or not valid.any() or not torch.isfinite(priority[valid]).all()):
            raise ValueError('需要有效的逐点分数和原块掩码')
        self.shape = valid.shape
        ids = np.flatnonzero(valid.numpy())
        value = priority.detach().numpy().ravel()[ids].astype(np.float64)
        order = np.argsort(-value, kind='stable')
        self.ids = ids[order]
        self.value = (value[order]-value.mean())/max(value.std(), 1e-6)
        self.geometry, self.gain = prefix_uses(self.ids//BLOCK)
        self.rates = np.diff(THREE_RATES)

    def cost(self, lengths):
        k, j, h = lengths
        return (self.geometry[k] + self.gain[k] + self.gain[j] + self.gain[h]
                + k*self.rates[0] + j*self.rates[1] + h*self.rates[2])

    def layout(self, lengths):
        k, j, h = lengths
        if not (0 <= h <= j <= k <= len(self.ids)):
            raise ValueError('前缀长度不合法')
        q = np.zeros(self.shape, dtype=np.int64)
        q.flat[self.ids[:k]] = 1
        q.flat[self.ids[:j]] = 2
        q.flat[self.ids[:h]] = 3
        return torch.from_numpy(q)

    def control(self, lengths, cap):
        """固定正档数量的对照。坐标树若超支，从分数最低的 q3 起退档。"""
        k, j, h = map(int, lengths)
        if self.cost((k, j, h)) > cap:
            if self.cost((k, j, 0)) > cap:
                raise ValueError('预算不足以保持对照中的原保留数和 q2 前缀数')
            costs = self.cost((k, j, np.arange(h+1)))
            h = int(np.searchsorted(costs, cap, side='right')-1)
        return self.layout((k, j, h))

    def initial_gaps(self, lengths):
        # 从训练场景的原总量起步，只把两个分数间隔交给后续搜索。
        cuts = [self.value[max(0, min(int(n)-1, len(self.ids)-1))] for n in lengths]
        return tuple(map(float, np.diff(cuts)))

    def project(self, gaps, cap):
        """按相对优先级取可支付的最长前缀。坐标树合并时总成本可能下降。"""
        if len(gaps) != 2 or not np.isfinite(gaps).all() or min(gaps) < 0:
            raise ValueError('两个升级门槛间隔必须有限且非负')
        # 分数相同先发低档。每点的三个增量天然有序。
        a, b = gaps
        bids = np.concatenate((self.value, self.value-a, self.value-a-b))
        event = np.argsort(-bids, kind='stable') // len(self.ids)
        # 全量检查各候选，避免在非单调的坐标树账本上二分。
        used = np.cumsum(self.rates[event])
        levels = []
        for t in range(3):
            n = np.cumsum(event == t)
            used += self.gain[n]
            if t == 0:
                used += self.geometry[n]
            levels.append(n)
        feasible = np.flatnonzero(used <= cap)
        if not len(feasible):
            raise ValueError('预算不足以发送一个非空包')
        index = feasible[-1]
        return tuple(int(n[index]) for n in levels)


def lengths(q):
    return tuple(int((q >= t).sum()) for t in (1, 2, 3))


@torch.no_grad()
def own_scores(net, data, batch):
    device = next(net.parameters()).device
    return torch.cat([net.own(net.embed(data.points[i:i+batch].to(device).float())).squeeze(-1).cpu()
                      for i in range(0, len(data.valid), batch)])


class GlobalPolicy:
    """第一遍用自身分数预测保留名单，第二遍按候选邻居修正并重新竞争全部名额。"""
    def __init__(self, net, data, batch):
        self.net, self.data, self.batch = net, data, batch
        self.own = SceneBudget(own_scores(net, data, batch), data.valid)

    def contextual(self, kept):
        # 原块内初选和全局初选使用同一个自身分数。每块只需获知局部截断位置。
        quota = (self.own.layout((kept, 0, 0)) > 0).sum(1)
        fresh = replace(self.data, quota=quota)
        return SceneBudget(scores(self.net, fresh, self.batch), fresh.valid)

    def allocate(self, gaps, cap):
        first = self.own.project(gaps, cap)
        refined = self.contextual(first[0])
        return refined.layout(refined.project(gaps, cap))


def neighborhood(center, step):
    """同一轮共用训练相机和信道噪声，用实际整帧损失决定门槛移动方向。"""
    a, b = center
    points = [center, (max(0., a-step), b), (a+step, b), (a, max(0., b-step)), (a, b+step)]
    return list(dict.fromkeys(points))
