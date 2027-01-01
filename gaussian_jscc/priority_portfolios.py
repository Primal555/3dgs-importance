"""以等复信道使用次数构造整组干预，方向导数只用于挑选，成组实测决定监督。"""
from dataclasses import dataclass

import torch

from .context_allocation_cost import AllocationUses
from .context_keep import original_order
from .priority_panels import DRAWS, PANELS
from .sibling_geometry import BLOCK


@dataclass
class Proposal:
    name: str
    edits: torch.Tensor       # [组数, 每组动作数, (Morton 行, 增量编号, 正负方向)]
    layout: torch.Tensor
    predicted: torch.Tensor   # 每组相机上，整份名单的预测失真降幅

    def fields(self, scene, before):
        ledger = AllocationUses(scene, original_order(scene, self.layout), 3).fields
        if sum(ledger.values()) != sum(before.values()):
            raise ValueError(f'{self.name} 改变了整场复信道使用次数')
        return ledger


def increments(shadow):
    """原始导数给出 q1、q2、q3 相对消失的收益。照片保持只在 q0 边界出现一次。"""
    if shadow.shape[-2:] != (PANELS, 7) or not shadow.isfinite().all():
        raise ValueError('需要三组相机上的全点梯度')
    d = shadow[..., :3]+shadow[..., 3:6]/3
    return torch.cat((d[..., :1]+shadow[..., 6:7], d.diff(dim=-1)), -1)


def proposal(name, edits, q, valid, values):
    ids, level, sign = edits.flatten(0, 1).T
    if (not len(ids) or len(torch.unique(ids)) != len(ids) or not valid.flatten()[ids].all()
            or not (sign.abs() == 1).all() or not ((level >= 0) & (level <= 2)).all()
            or not torch.equal(q.flatten()[ids], level+(sign < 0).long())):
        raise ValueError('候选重叠、阶次错误或包含填充点')
    after = q.contiguous().clone()
    after.view(-1)[ids] += sign
    if not torch.equal(after.amax(1), q.amax(1)):
        raise ValueError('换档意外增加或释放了块增益')
    delta = values.flatten(0, 1)[ids, :, level].double()*sign[:, None]
    return Proposal(name, edits, after, delta.sum(0)/valid.sum())


def _pool(q, valid, bids, estimate, k, sign):
    # 每个区域先找报价最接近边界的候选，再用全点渲染导数挑选。
    eligible = valid & (q == k+int(sign < 0))
    n = (q > k).sum(1)
    if k == 0:
        # n=4j+1 -> 4j+2 仅多一个最细节子带，增加 12 次 XYZ 和 8 次属性。
        # 反向完全对称。保留上层树、块量程和所有块增益。
        eligible &= ((n >= 9) & (n % 4 == (1 if sign > 0 else 2)))[:, None]
    else:
        eligible &= (n > int(sign < 0))[:, None]
    order = (sign*bids[..., k]).masked_fill(~eligible, -torch.inf)
    near = order.argsort(dim=1, descending=True, stable=True)[:, :8]
    value = (sign*estimate[..., k]).masked_fill(~eligible, -torch.inf)
    candidates = value.gather(1, near)
    best, slot = candidates.max(1)
    ids = torch.arange(len(q))*BLOCK+near.gather(1, slot[:, None]).flatten()
    return ids, best


def _match(pools, actions, limit):
    """每个动作从不同块抽取。逐列轮流挑选，防止缺少候选的类别被抢空。"""
    ordered = {}
    for key in set(actions):
        score = pools[key][1]
        rows = score.argsort(descending=True, stable=True)
        ordered[key] = iter(rows[score[rows].isfinite()].tolist())
    priority = sorted(range(len(actions)), key=lambda j: int(pools[actions[j]][1].isfinite().sum()))
    result, busy = [], set()
    for _ in range(limit):
        moves = [None]*len(actions)
        for j in priority:
            key = actions[j]
            block = next((b for b in ordered[key] if b not in busy), None)
            if block is None:
                return result
            busy.add(block)
            moves[j] = (int(pools[key][0][block]), *key)
        result.append(moves)
    return result


def linked_moves(q, valid, data, bids, estimate, limit):
    """同一块内同时重开一个点、给它的真实邻居升档，并释放另一对的额度。"""
    width = min(16, BLOCK)
    # 每块取门槛附近的候选 q0，沿真实邻接边寻找 q1 支持点。
    low = bids[..., 0].masked_fill(~(valid & (q == 0)), -torch.inf)
    keep = low.argsort(dim=1, descending=True, stable=True)[:, :width]
    rows = torch.arange(len(q))[:, None]
    ids = data.ids[rows, keep].long()
    rx = rows[..., None]
    allowed = (data.edges[rows, keep] > 0) & (q[rx, ids] == 1) & low.gather(1, keep).isfinite()[..., None]
    u = estimate[..., 0][rows, keep][..., None]+estimate[..., 1][rx, ids]
    best, index = u.masked_fill(~allowed, -torch.inf).flatten(1).max(1)
    supporter = ids.flatten(1).gather(1, index[:, None])
    reopen = keep.gather(1, index[:, None]//ids.size(2))
    other = (q == 1).scatter(1, supporter, False)

    def donor(mask, k):
        near = bids[..., k].masked_fill(~mask, torch.inf).argsort(dim=1, stable=True)[:, :width]
        cost = estimate[..., k].masked_fill(~mask, torch.inf).gather(1, near)
        val, idx = cost.min(1)
        return near.gather(1, idx[:, None]).flatten(), val

    drop, a = donor(other, 0)
    demote, b = donor(q == 2, 1)
    score = best-a-b
    ranked = score.argsort(descending=True, stable=True)
    take = ranked[score[ranked].isfinite()][:limit]
    if not len(take):
        return None
    ids = torch.stack((reopen.flatten(), supporter.flatten(), drop, demote), 1)[take]+take[:, None]*BLOCK
    steps = ids.new_tensor([[0, 1], [1, 1], [0, -1], [1, -1]])
    return torch.cat((ids[..., None], steps.expand(len(ids), -1, -1)), -1)


def candidates(q, valid, data, bids, shadow):
    values = increments(shadow)
    estimate = values.mean(2)
    pools = {(k, sign): _pool(q, valid, bids, estimate, k, sign) for k in range(3) for sign in (-1, 1)}
    # 每份干预覆盖至多约 1/4 的块，分散到不同区域。两个家族均检查正反方向。
    for name, keys in (('keep', [(0, 1)]*2+[(1, -1), (2, -1)]),
                       ('upgrade', [(1, 1)]*3+[(2, -1)]*2)):
        both = []
        for sign in (1, -1):
            actions = [(k, s*sign) for k, s in keys]
            both.append(_match(pools, actions, max(1, len(q)//(4*len(actions)))))
        common = min(map(len, both))
        if common:
            for suffix, result in zip(('forward', 'reverse'), both):
                yield proposal(name+'_'+suffix, torch.tensor(result[:common]), q, valid, values)
    moves = linked_moves(q, valid, data, bids, estimate, max(1, len(q)//4))
    if moves is not None:
        yield proposal('linked', moves, q, valid, values)


def evidence(option, before, after):
    """每份干预只提供一个监督目标。四次噪声不重复计作四组独立相机。"""
    if before.shape != (PANELS, DRAWS, 3) or after.shape != before.shape:
        raise ValueError('整组实测缺少相机、噪声或损失分量')
    parts = (before-after).double()
    if not parts.isfinite().all() or parts[..., 2].var(1).max() > 1.e-20:
        raise ValueError('非有限值或纯语义旁路随信道试次变化')
    gain = parts @ parts.new_tensor([1., 1/3, 1.])
    panels = gain.mean(1)
    avg = panels.mean()
    confidence = avg.abs()/(avg.abs()+panels.std()/PANELS**.5+
                            (gain.var(1).mean()/(PANELS*DRAWS)).sqrt()).clamp_min(1.e-20)
    prediction = option.predicted
    return dict(name=option.name, groups=len(option.edits), before=before.tolist(), after=after.tolist(),
                gain=float(avg), panels=panels.tolist(), confidence=float(confidence),
                predicted=prediction.tolist(), agreement=float((panels*prediction > 0).double().mean()))
