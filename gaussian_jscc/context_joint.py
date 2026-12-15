"""固定每块各档点数，分别学习正档升级价值和 q0 候选的四种去向。"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .context_keep import rank_loss, select
from .pointnet_context import gather


def counts(q, valid):
    if q.shape != valid.shape or ((q < 0) | (q > 3)).any() or q[~valid].any():
        raise ValueError('布局含非法档位或非零填充')
    return torch.stack([((q == k) & valid).sum(1) for k in range(4)], 1)


def assign(keep, budget, gains):
    """两个输出分别表示 q2 和 q3 相对 q1 的收益。高档先选，剩余名额给 q2。"""
    if (not torch.equal(keep.sum(1), budget[:, 1:].sum(1)) or
            not torch.isfinite(gains).all() or (budget < 0).any()):
        raise ValueError('保留数与正档配额不匹配或分数异常')
    high = select(gains[..., 1], keep, budget[:, 3])
    middle = select(gains[..., 0], keep & ~high, budget[:, 2])
    return keep.long() + middle.long() + 2*high.long()


class Upgrade(nn.Module):
    """全点打分。统计接收邻居的信息和被其余保留点读取的机会。"""
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(187, 48), nn.SiLU(), nn.Linear(48, 16))
        self.head = nn.Sequential(nn.Linear(16*3+4, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, data, priority, keep):
        h = self.embed(data.points)
        edges = data.edges * gather(keep, data.ids)
        mass = edges.sum(2, keepdim=True)
        pool = (gather(h, data.ids)*edges[..., None]).sum(2) / mass.clamp_min(1e-6)
        reverse = data.edges * keep[..., None]
        available = data.edges.sum(2, keepdim=True)
        requested = reverse/available.clamp_min(1e-6)
        readers = priority.new_zeros(priority.shape).scatter_add_(
            1, data.ids.flatten(1), requested.flatten(1))
        stats = torch.stack((priority, readers.log1p(), mass.squeeze(-1).log1p(),
                             available.squeeze(-1).log1p()), -1)
        return self.head(torch.cat((h, pool, (h-pool).abs(), stats), -1))


def upgrade_loss(pred, gain, valid):
    # 仅在同块内比较升级收益。填充位置不能成为监督样本。
    order = torch.rand_like(pred[..., 0]).masked_fill(~valid, 2.).argsort(1)
    live = valid.gather(1, order)
    offset = torch.arange(valid.size(1), device=order.device)[None] + 1
    peer = order.gather(1, offset % valid.sum(1, keepdim=True).clamp_min(1))
    def difference(x):
        return (gather(x, order)-gather(x, peer)).masked_fill(~live[..., None], 0.)
    gap, target = difference(pred), difference(gain)
    return rank_loss(gap, target)


@torch.no_grad()
def predict(net, data, priority, keep, batch):
    device = next(net.parameters()).device
    outputs = []
    for i in range(0, len(keep), batch):
        sl = slice(i, i+batch)
        outputs.append(net(data.batch(sl, device), priority[sl].to(device), keep[sl].to(device)).cpu())
    return torch.cat(outputs)


@dataclass
class Candidates:
    rows: torch.Tensor
    slots: torch.Tensor  # 每行依次为初始 q0、q1、q2、q3 的块内位置

    def subset(self, index):
        return Candidates(self.rows[index], self.slots[index])

    def apply(self, layout, action):
        """A 原为 q0。A 回来时 B 退出，若 A 拿高档，原高档点降到 q1。"""
        if (action.shape != self.rows.shape or (action < 0).any() or (action > 3).any()
                or len(self.rows.unique()) != len(self.rows)):
            raise ValueError('每个候选块需要一个 q0 至 q3 动作')
        rows = self.rows[:, None]
        original = layout[rows, self.slots]
        if not torch.equal(original, torch.arange(4).expand_as(original)):
            raise ValueError('候选与当前布局不一致')
        perms = layout.new_tensor([[0, 1, 2, 3], [1, 0, 2, 3], [2, 0, 1, 3], [3, 0, 2, 1]])
        q = layout.clone()
        q[rows, self.slots] = perms[action]
        return q


def candidates(layout, valid, priority, gains):
    """每块最多提出一个改动。缺少任一档时维持当前布局。"""
    rows = torch.where((counts(layout, valid) > 0).all(1))[0]
    q = layout[rows]
    score = priority[rows]
    boundary = select(score, (q == 0) & valid[rows], torch.full_like(rows, 8))
    a = gains[rows].amax(-1).masked_fill(~boundary, -torch.inf).argmax(1)
    b = score.masked_fill(q != 1, torch.inf).argmin(1)
    c = gains[rows, :, 0].masked_fill(q != 2, torch.inf).argmin(1)
    d = gains[rows, :, 1].masked_fill(q != 3, torch.inf).argmin(1)
    return Candidates(rows, torch.stack((a, b, c, d), 1))


@torch.no_grad()
def candidate_features(data, priority, gains, layout, pairs, frozen, batch):
    """仅接入发送端全点属性、初选特征和暂定布局，包含 q0 候选的邻接信息。"""
    device = next(frozen.parameters()).device
    result = []
    for i in range(0, len(pairs.rows), batch):
        pair = pairs.subset(slice(i, i+batch))
        rows, slots = pair.rows, pair.slots.to(device)
        sample = data.batch(rows, device)
        ids, weight = gather(sample.ids, slots), gather(sample.edges, slots)
        donors = gather(layout[rows].to(device), ids)
        by_tier = (F.one_hot(donors, 4) * weight[..., None]).sum(2).log1p()
        hidden = frozen.embed(gather(sample.points, slots))
        score = gather(priority[rows].to(device), slots).unsqueeze(-1)
        value = gather(gains[rows].to(device), slots)
        result.append(torch.cat((hidden, score, value, by_tier), -1).flatten(1).cpu())
    return torch.cat(result) if result else torch.empty(0, 124)


class Reentry(nn.Module):
    """预测相对维持初选的三项损失变化，固定 q0 的相对代价为零。"""
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(124))
        self.register_buffer('scale', torch.ones(124))
        self.net = nn.Sequential(nn.Linear(124, 24), nn.SiLU(), nn.Linear(24, 3))

    def forward(self, x):
        pred = self.net(((x-self.mean)/self.scale).clamp(-5, 5))
        return F.pad(pred, (1, 0))

    @torch.no_grad()
    def decide(self, x):
        loss = self(x)
        if not torch.isfinite(loss).all():
            raise FloatingPointError('换点预测出现无效数值')
        return loss.argmin(1)


def fit_reentry(net, features, deltas, rng, epochs=16):
    """同一批块在独立噪声下的局部渲染差值。只在训练集内拟合尺度。"""
    if deltas.shape[1:] != (len(features), 3) or not torch.isfinite(deltas).all():
        raise ValueError('需要每个候选相对 q0 的三份损失差值')
    target = deltas.mean(0)
    valid = target.abs().amax(1) > 0
    if valid.sum() < 2:
        raise ValueError('可见换点候选数不足')
    x, y = features[valid], target[valid]
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, correction=0).clamp_min(1e-3))
    y = (y/y.abs().mean().clamp_min(1e-20)).clamp(-6, 6)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=rng).split(64):
            loss = F.smooth_l1_loss(net(x[idx])[:, 1:], y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return int(valid.sum())
