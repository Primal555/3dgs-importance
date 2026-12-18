"""冻结基础重要性和块内名额，分别学习两道升档边界的逐点修正。"""
import torch
from torch import nn
from torch.nn import functional as F

from .context_exchange import descriptors, verify
from .context_keep import select


def priority_map(ranking):
    # 保留旧版标准化分数的双精度与同分时的 Morton 行序。
    score = torch.zeros(ranking.shape, dtype=torch.float64)
    score.view(-1)[ranking.ids] = torch.as_tensor(ranking.value)
    return score


def layout(base, score, correction):
    """两次排名都只在原保留集合中竞争，先分配增强层一，再分配增强层二。"""
    if (score.shape != base.shape or correction.shape != (*base.shape, 2)
            or not correction.isfinite().all() or not score.isfinite().all()):
        raise ValueError('共享分数或升档修正无效')
    kept = base > 0
    second = select(score+correction[..., 0], kept, (base >= 2).sum(1))
    third = select(score+correction[..., 1], second, (base == 3).sum(1))
    result = kept.long()+second.long()+third.long()
    verify(base, result)
    return result


def candidates(base, score, seed):
    """每个有效块每次只交换一对。先抽边界附近的点，再扩大到两侧各 24 个点。"""
    rng = torch.Generator().manual_seed(seed)
    for low in (1, 2):
        blocks = torch.where((base == low).any(1) & (base == low+1).any(1))[0]
        if not len(blocks):
            continue
        q, s = base[blocks], score[blocks]
        lo = s.masked_fill(q != low, -torch.inf).argsort(dim=1, descending=True, stable=True)
        hi = s.masked_fill(q != low+1, torch.inf).argsort(dim=1, stable=True)
        offset = torch.arange(len(q))
        previous = None
        for width in (6, 24):
            left = (q == low).sum(1).clamp_max(width)
            right = (q == low+1).sum(1).clamp_max(width)
            count = left*right
            if previous is None:
                key = (torch.rand(len(q), generator=rng)*count).long()
                keep = count > 0
            else:
                skip = previous[0]*right+previous[1]
                key = (torch.rand(len(q), generator=rng)*(count-1)).long()
                key += (key >= skip).long()
                keep = count > 1
            previous = (key//right, key % right)
            if not keep.any():
                continue
            row = blocks[keep]
            a = lo[offset[keep], previous[0][keep]]
            b = hi[offset[keep], previous[1][keep]]
            alt = base.clone()
            alt[row, a], alt[row, b] = low+1, low
            verify(base, alt)
            yield alt, torch.stack((row, a, b, torch.full_like(row, low-1)), 1)


def features(data, base, score, sl):
    # 原属性、128 维语义和邻域统计仅来自发送端。排序分数经独立的恒等路径加入。
    summary = descriptors(data, base, score.float(), sl)
    return torch.cat((data.points[sl].float(), summary[..., 1:]), dim=2)


class PriorityResidual(nn.Module):
    def __init__(self, dim, radius):
        super().__init__()
        if not radius > 0:
            raise ValueError('需要非零的升档门槛间隔')
        self.register_buffer('center', torch.zeros(dim))
        self.register_buffer('scale', torch.ones(dim))
        self.register_buffer('radius', torch.tensor(float(radius)))
        self.net = nn.Sequential(nn.Linear(dim, 256), nn.LayerNorm(256), nn.SiLU(),
                                 nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.radius * self.net(((x-self.center)/self.scale).clamp(-6, 6)).tanh()


def targets(gain, head):
    """同一对点共用视角、跨噪声估计可靠性。方向冲突会降低权重。"""
    if gain.ndim != 2 or len(gain) != len(head) or gain.size(1) < 2 or not gain.isfinite().all():
        raise ValueError('需要逐对记录多个噪声试次')
    mean = gain.mean(1)
    confidence = mean.abs()/(mean.abs()+gain.std(1, unbiased=False)).clamp_min(1.e-20)
    w = torch.zeros_like(mean)
    for k in (0, 1):
        rows = (head == k) & (mean != 0)
        if not rows.any():
            raise ValueError('缺少某个升档方向的有效训练反馈')
        size = mean[rows].abs()
        # 两种升级分别归一化，以免少数极大失真主导排序。
        w[rows] = confidence[rows]*(size/size.mean()).clamp_max(4.).sqrt()
        w[rows] /= w[rows].sum()
    return (mean > 0).float(), (w*(len(w)/2)).float()


def pair_logits(net, x, gap, head):
    """正数表示把较高档名额转给当前较低档点。gap 是两点原始重要性之差。"""
    delta = net(x).gather(2, head[:, None, None].expand(-1, 2, 1)).squeeze(-1)
    return (gap+delta[:, 0]-delta[:, 1])/net.radius, delta/net.radius


@torch.enable_grad()
def fit(x, gap, head, gain, radius, seed, device, epochs=20, *, replicated=False):
    if x.ndim != 3 or x.size(1) != 2 or not x.isfinite().all() or (gap > 0).any():
        raise ValueError('交换样本必须依次输入低档和高档点，并使用旧版降序排名')
    if replicated:
        from .priority_panels import panel_targets
        target, w = panel_targets(gap, head, gain, radius)
        take = w > 0
        x, gap, head, target, w = [z[take] for z in (x, gap, head, target, w)]
        w = w/w.mean()
    else:
        target, w = targets(gain, head)
    torch.manual_seed(seed)
    net = PriorityResidual(x.size(-1), radius).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    x, gap, head, target, w = [t.to(device) for t in (x, gap.float(), head, target, w)]
    net.center.copy_(x.mean((0, 1)))
    net.scale.copy_(x.std((0, 1)).clamp_min(.001))
    for epoch in range(epochs):
        losses = []
        for ids in torch.randperm(len(x), device=device).split(512):
            logits, residual = pair_logits(net, x[ids], gap[ids], head[ids])
            loss = F.binary_cross_entropy_with_logits(logits, target[ids], weight=w[ids])
            loss = loss+.025*residual.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        if (epoch+1) % 5 == 0:
            print('epoch', epoch+1, 'pair loss', float(torch.stack(losses).mean()), flush=True)
    return net.eval()
