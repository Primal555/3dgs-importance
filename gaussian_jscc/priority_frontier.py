"""同一预算下比较增加保留点与提升已有点的档位。推理仅使用发送端信息。"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .context_budget import prefix_uses
from .progressive_attribute_channel import THREE_RATES
from .sibling_geometry import BLOCK


@dataclass
class Choice:
    tiers: torch.Tensor
    uses: int
    base: int        # 所有保留点的坐标、q1 与首层块增益
    kept: int
    original: bool


class Frontier:
    """一次排序，复用整条保留成本曲线和两道增强层的优先顺序。"""
    def __init__(self, scores, valid, cap, free):
        if (valid.ndim != 2 or valid.shape[1] != BLOCK or valid.dtype != torch.bool
                or not valid.any() or scores.shape != (*valid.shape, 3)
                or not scores[valid].isfinite().all() or cap <= 0):
            raise ValueError('需要原始块、三道增量评分和正预算')
        # 下一次开点可能触发上层坐标树变化。只比较自由组已经实际支付的额度。
        self.shape, self.cap = valid.shape, int(free[1])
        self.ids = np.flatnonzero(valid.cpu().numpy())
        bids = scores.detach().cpu().numpy().reshape(-1, 3)[self.ids]
        self.order = self.ids[np.argsort(-bids[:, 0], kind='stable')]
        geo, gain = prefix_uses(self.order//BLOCK)
        k = np.arange(len(geo))
        self.base = geo+gain+THREE_RATES[1]*k
        full = geo+3*gain+THREE_RATES[3]*k
        # 坐标树尾组会重排，不能假设成本单调。去掉无法花完预算的过短名单。
        feasible = np.flatnonzero((self.base <= self.cap) & (full >= self.cap))
        q, cost = free
        self.center = int((q > 0).sum())
        if (q.shape != valid.shape or q[~valid].any() or (q < 0).any() or (q > 3).any()
                or not self.center or not 0 < cost <= cap
                or not (q.flatten()[self.order[:self.center]] > 0).all()):
            raise ValueError('自由组与保留评分、原始块或预算不匹配')
        self.free = Choice(q, int(cost), int(self.base[self.center]), self.center, True)
        self.feasible = feasible
        # 固定保留集合后，增强层沿用 project 的稳定排序和前缀约束。
        upgrade = np.minimum.accumulate(bids[:, 1:], axis=1).T.ravel()
        ranked = np.argsort(-upgrade, kind='stable')
        self.rows = self.ids[ranked % len(self.ids)]
        self.level = 1+ranked//len(self.ids)

    def at(self, count):
        if count == self.center:
            return self.free
        if not 0 < count <= len(self.ids) or self.base[count] > self.cap:
            raise ValueError('保留集合超出预算或原始点数')
        keep = np.zeros(np.prod(self.shape), dtype=bool)
        keep[self.order[:count]] = True
        take = keep[self.rows]
        rows, tier = self.rows[take], self.level[take]
        # 每个活动块的每个增强层只收一次增益。即使块内所有点都升档也不重复计费。
        first = np.full(3*self.shape[0], len(rows), dtype=np.int64)
        np.minimum.at(first, tier*self.shape[0]+rows//BLOCK, np.arange(len(rows)))
        cost = np.diff(THREE_RATES)[tier]
        cost[first[first < len(rows)]] += 6
        np.cumsum(cost, out=cost)
        n = np.searchsorted(cost, self.cap-self.base[count], side='right')
        total = int(self.base[count] + (cost[n-1] if n else 0))
        q = np.bincount(rows[:n], minlength=keep.size).astype(np.int64, copy=False)
        q += keep
        return Choice(torch.from_numpy(q.reshape(self.shape)), total, int(self.base[count]), count, False)

    def counts(self, sections):
        """从当前报价向两侧按实际基础开销等距取样。每个高斯都能再次进入排序。"""
        if sections < 1:
            raise ValueError('区间数必须为正')
        chosen = {self.center}
        for side in (self.feasible[self.feasible < self.center], self.feasible[self.feasible > self.center]):
            if not len(side):
                continue
            costs = self.base[side]
            end = costs.min() if side[0] < self.center else costs.max()
            for value in np.linspace(self.free.base, end, sections+1)[1:]:
                chosen.add(int(side[np.abs(costs-value).argmin()]))
        return sorted(chosen)


def describe_choices(scores, data, choices, *, device, chunk):
    """对每一层的实发增量统计数量、报价分布和可利用它的邻域。

    先按原始块计算，再对整场求和。未发送的点不充当接收端的邻居。
    """
    valid = data.valid
    if not choices or chunk <= 0 or any(c.tiers.shape != valid.shape for c in choices):
        raise ValueError('候选名单与原始点云不符')
    n = int(valid.sum())
    # 三种增量共用同一把尺。保留修正后的全局分差。
    flat = scores[valid].double()
    center, scale = flat.mean(), flat.std(unbiased=False).clamp_min(1.e-6)
    stats = []
    levels = torch.arange(3, device=device)
    for start in range(0, len(valid), chunk):
        sl = slice(start, start+chunk)
        z = ((scores[sl].double()-center)/scale).to(device)
        ids = data.ids[sl].to(device).long()
        weights = data.edges[sl].to(device).double()
        weights = weights/weights.sum(-1, keepdim=True).clamp_min(1.e-12)
        live = valid[sl].to(device)
        # 每个发送增量用单调基函数表示，整场差分时相同的成员会抵消。
        basis = torch.stack((torch.ones_like(z), z.sigmoid(), F.softplus(z)), -1)
        parts = []
        block = torch.arange(len(z), device=device)[:, None, None]
        for choice in choices:
            q = choice.tiers[sl].to(device)
            present = (q[..., None] > levels) & live[..., None]
            local = (basis*present[..., None]).sum(1)
            neighbor = q[block, ids]
            readers = weights*((q > 0) & live)[..., None]
            support = torch.stack([(readers*(neighbor > level)).sum((1, 2)) for level in range(3)], -1)
            parts.append(torch.cat((local, support[..., None]), -1))
        stats.append(torch.stack(parts).cpu())
    return torch.cat(stats, 1).sum(1)/n


class JointValue(nn.Module):
    """三种增量使用统一的渲染收益单位。整组实测只监督两个完整布局之间的差。"""
    def __init__(self):
        super().__init__()
        self.curve = nn.Parameter(torch.zeros(3, 3, dtype=torch.double))
        self.neighbors = nn.Parameter(torch.zeros(3, 1, dtype=torch.double))

    def terms(self, stats):
        # 数量和邻域的净价值可正可负，单点价值随同档报价单调递增。
        w = torch.cat((self.curve[:, :1], F.softplus(self.curve[:, 1:]), self.neighbors), 1)
        return (stats*w).sum(-1)

    def forward(self, stats):
        return self.terms(stats).sum(-1)

    @torch.no_grad()
    def choose(self, stats, choices):
        value = self(stats)
        if value.shape != (len(choices),) or not value.isfinite().all():
            raise ValueError('整场预估收益无效')
        # 相同预估收益时优先复用原方案。
        return max(range(len(choices)), key=lambda i: (float(value[i]), choices[i].original))


def comparisons(stats, base, cap, distortion):
    """比较相邻名单和跨区间名单。两侧分母均为这次实际转移的预算份额。"""
    n = len(stats)
    if (n < 2 or stats.shape != (n, 3, 4) or distortion.ndim != 3 or len(distortion) != n
            or not torch.isfinite(distortion).all() or (distortion <= 0).any() or cap <= 0):
        raise ValueError('需要两个以上同预算的完整配对实测')
    a, b = torch.triu_indices(n, n, offset=1)
    prices = torch.as_tensor(base, dtype=torch.double)
    moved = (prices[b]-prices[a])/cap
    if (moved <= 0).any() or (prices > cap).any():
        raise ValueError('基础交付开销必须严格递增且不超过上限')
    # 先按同相机、同噪声求差，再聚合。不同场景的绝对失真尺度不同。
    paired = (distortion[a]-distortion[b])/distortion.mean()
    return dict(x=(stats[b]-stats[a])/moved[:, None, None],
                y=paired.mean((1, 2))/moved, moved=moved, by_panel=paired.mean(2))


def fit(cells):
    """每个场景、每个预算等权。记录实际重开与升档反馈的梯度方向。"""
    if not cells:
        raise ValueError('缺少训练反馈')
    model = JointValue()
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=160, line_search_fn='strong_wolfe')

    def loss(cell):
        return F.smooth_l1_loss(model(cell['x']), cell['y'])

    def objective():
        optimizer.zero_grad(set_to_none=True)
        error = torch.stack([loss(cell) for cell in cells]).mean()
        total = error + .001*sum(p.square().sum() for p in model.parameters())
        total.backward()
        if not total.isfinite() or any(not p.grad.isfinite().all() for p in model.parameters()):
            raise FloatingPointError('同预算整场价值学习出现非有限值')
        return total

    def audit():
        rows = []
        for cell in cells:
            error = loss(cell)
            g = torch.autograd.grad(error, tuple(model.parameters()))
            rows.append(torch.cat(g, dim=1))
        vector = torch.stack(rows)
        avg = vector.mean(0).flatten()
        return dict(loss=float(objective().detach()), gradients=vector.norm(dim=2).tolist(),
                    cosine=[None if v.norm()*avg.norm() < 1.e-16 else
                            float(F.cosine_similarity(v.flatten(), avg, dim=0, eps=1.e-16)) for v in vector])

    before = audit()
    optimizer.step(objective)
    after = audit()
    return model.eval().requires_grad_(False), dict(before=before, after=after)
