"""四个动作在全场景竞争。搜索用坐标上层树的线性下界，返回前核对精确复信道开销。"""
import numpy as np
import torch

from .context_allocation_cost import _block_terms, _geometry
from .progressive_attribute_channel import THREE_RATES
from .sibling_geometry import BLOCK
from .sibling_position_channel import RATES, ROOT_PAGE


def block_costs():
    # 空间块内前三层单独计费，其余树的输入只有剩余中心数。
    terms = _block_terms(np.arange(BLOCK+1))
    groups = terms[:, 0]-terms[:, 1:4].sum(1)
    local = 39*terms[:, 4]+(terms[:, 1:4]*(3*np.array(RATES[:3])+6)).sum(1)
    period = 32*ROOT_PAGE
    upper = sum(_geometry(np.array([period, 0, 0, 0, 0])).values())-896
    return local+groups*(upper/period), terms


def exact_charge(terms, attributes, levels):
    return int(sum(_geometry(np.asarray(terms, dtype=np.int64)).values())+attributes+6*levels)


class Auction:
    """给定一次前馈的有符号收益，按资源单价在每块同时选择保留数和正档。"""

    def __init__(self, values, valid):
        if (values.shape != (*valid.shape, 3) or valid.ndim != 2 or valid.size(1) != BLOCK
                or not valid.any() or not values[valid].isfinite().all()):
            raise ValueError('分配器需要有效的三档收益和原始块掩码')
        self.valid = valid
        self.values = values.float().masked_fill(~valid[..., None], -torch.inf)
        costs, terms = block_costs()
        self.local = values.new_tensor(costs[1:], dtype=torch.float32)
        self.terms = torch.as_tensor(terms, device=values.device)
        self.rates = self.terms.new_tensor(THREE_RATES)
        self.rank = torch.arange(BLOCK, device=values.device)

    def charge(self, q):
        terms = self.terms[(q > 0).sum(1)].sum(0)
        stats = torch.cat((terms, self.rates[q].sum().view(1), q.amax(1).sum().view(1)))
        x = stats.tolist()
        return exact_charge(x[:-2], x[-2], x[-1])

    def offer(self, price):
        # 对每个允许的最高档 h，按 max_{1<=k<=h}(收益－属性价) 排名。
        # 枚举全部保留数量，包含坐标树非单调的尾组以及第一次激活前缀的开销。
        v = self.values-price*self.rates[1:].float()
        high = v[:, :, 0]
        tier = torch.ones_like(high, dtype=torch.long)
        best = torch.zeros(len(v), device=v.device)
        q = torch.zeros_like(tier)
        for k in (1, 2, 3):
            if k > 1:
                change = v[:, :, k-1] > high
                tier = torch.where(change, k, tier)
                high = torch.maximum(high, v[:, :, k-1])
            score, order = high.sort(dim=1, descending=True, stable=True)
            totals = score.cumsum(1)-price*(self.local+6*k)
            opt, end = totals.max(1)
            keep = torch.zeros_like(q, dtype=torch.bool).scatter_(1, order, self.rank <= end[:, None])
            q = torch.where((opt > best)[:, None], tier*keep, q)
            best = torch.maximum(opt, best)
        return q

    @torch.no_grad()
    def solve(self, cap, iterations=21):
        if cap < exact_charge(self.terms[1].tolist(), THREE_RATES[1], 1):
            raise ValueError('不足以发送一个 q1')
        low, high = 0., max(0., float(self.values.max()))/THREE_RATES[1]
        feasible, used, chosen = None, 0, 0.
        for t in range(iterations+1):
            price = 0. if t == 0 else (low+high)/2
            q = self.offer(price)
            cost = self.charge(q)
            if cost > cap:
                low = price
            else:
                high = price
                if cost:
                    feasible, used, chosen = q, cost, price
                if t == 0 or cost == cap:
                    break
        if feasible is None:
            # 协议要求非空。只在全部正档净收益非正或预算极紧时使用。
            feasible = torch.zeros_like(self.valid, dtype=torch.long)
            feasible.view(-1)[self.values[..., 0].reshape(-1).argmax()] = 1
            used = self.charge(feasible)
        if not 0 < used <= cap or (feasible[~self.valid] != 0).any():
            raise RuntimeError('整包开销或尾块异常')
        return feasible.cpu(), dict(cap=int(cap), uses=used, price=chosen, remaining=int(cap-used))
