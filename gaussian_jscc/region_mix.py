"""在原 Morton 块内按实发等成本比较保留、向 q2 收拢和向 q1/q3 分散。"""
import torch
from torch import nn
from torch.nn import functional as F

from .context_exchange import descriptors
from .progressive_attribute_channel import THREE_RATES
from .sibling_geometry import BLOCK


ACTIONS = ('base', 'toward_q2', 'toward_q13')


def verify(base, candidate):
    if (base.shape != candidate.shape or base.ndim != 2 or base.shape[1] != BLOCK
            or base.dtype != torch.long or candidate.dtype != torch.long
            or any(((x < 0) | (x > 3)).any() for x in (base, candidate))):
        raise ValueError('需要原始块的 q0 至 q3 名单')
    rates = base.new_tensor(THREE_RATES)
    if (not torch.equal(base > 0, candidate > 0)
            or not torch.equal(base.amax(1), candidate.amax(1))
            or not torch.equal(rates[base].sum(1), rates[candidate].sum(1))):
        raise ValueError('块内保留点、增益层数或复符号总数改变')


def alternatives(base, score):
    """3×8 + 2×48 = 5×24。每块保留最高档，以免改变增益开销。"""
    verify(base, base)
    if score.shape != base.shape or not torch.isfinite(score[base > 0]).all():
        raise ValueError('保留点需要有限的发送优先级')
    n1, n2, n3 = [(base == k).sum(1) for k in range(1, 4)]
    merge = torch.minimum(n1//3, (n3-1).clamp_min(0)//2)
    split = (n2//5)*(n3 > 0)

    def top(tier, count):
        order = score.masked_fill(base != tier, -torch.inf).argsort(dim=1, descending=True, stable=True)
        return torch.zeros_like(base, dtype=torch.bool).scatter_(
            1, order, torch.arange(BLOCK)[None, :] < count[:, None])

    # 同档内沿用原优先级，分数并列时从同一排序的两端取点。
    toward_two = base.clone()
    toward_two[top(1, 3*merge) | ((base == 3) & ~top(3, n3-2*merge))] = 2
    toward_extremes = base.clone()
    toward_extremes[top(2, 2*split)] = 3
    toward_extremes[(base == 2) & ~top(2, n2-3*split)] = 1
    verify(base, toward_two)
    verify(base, toward_extremes)
    return torch.stack((base, toward_two, toward_extremes), 1)


def group_ids(base, candidate):
    # 收包后块内点序可变。块长和块序固定，两端均直接按实收行数汇总。
    verify(base, candidate)
    active = (candidate != base).any(1)
    rows = torch.arange(len(base)).masked_fill(~active, -1)
    return rows.repeat_interleave((base > 0).sum(1)).repeat(2)


@torch.no_grad()
def describe(data, plans, score):
    """发送端只看原属性、latent、邻域、基础优先级和候选名单。"""
    base = plans[:, 0]
    if base.shape != data.valid.shape or ((base > 0) & ~data.valid).any():
        raise ValueError('候选名单含无效点')
    batches = []
    for offset in range(0, len(base), 48):
        sl = slice(offset, offset+48)
        own = descriptors(data, base, score, sl)
        mask = base[sl] > 0
        count = mask.sum(1, keepdim=True).clamp_min(1)
        def pool(x, selected):
            return (x*selected[..., None]).sum(1)/selected.sum(1, keepdim=True).clamp_min(1)
        avg = pool(own, mask)
        std = pool((own-avg[:, None]).square(), mask).sqrt()
        levels = torch.stack([(base[sl] == k).sum(1) for k in (1, 2, 3)], 1)
        common = torch.cat((avg, std, levels/count, count/BLOCK), 1)
        rows = []
        for i in (1, 2):
            q = plans[sl, i]
            up, down = q > base[sl], q < base[sl]
            flags = torch.stack((up.sum(1), down.sum(1)), 1)/count
            rows.append(torch.cat((common, flags, pool(own, up), pool(own, down)), 1))
        batches.append(torch.stack(rows, 1))
    return torch.cat(batches)


class RegionValue(nn.Module):
    """两个候选共用评分器，输出相对原布局的渲染收益。"""
    def __init__(self, width):
        super().__init__()
        self.register_buffer('center', torch.zeros(width))
        self.register_buffer('scale', torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 24),
                                 nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x):
        return self.net(((x-self.center)/self.scale).clamp(-6, 6)).squeeze(-1)


@torch.enable_grad()
def fit(x, gain, seed):
    if (x.ndim != 2 or len(x) != len(gain) or gain.ndim != 1 or not len(x)
            or not x.isfinite().all() or not gain.isfinite().all()):
        raise ValueError('区域训练样本缺失或包含非有限值')
    live = gain.abs()[gain != 0]
    if not live.numel():
        raise ValueError('全部换档样本都没有可见渲染变化')
    torch.manual_seed(seed)
    model = RegionValue(x.shape[-1])
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(.001))
    # 全训练集使用同一尺度，保留零收益块，降低极端梯度的影响。
    target = (gain/live.quantile(.8)).float()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(24):
        for batch in torch.randperm(len(x), generator=rng).split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(x[batch]), target[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return model.state_dict()


@torch.no_grad()
def select(plans, features, state):
    net = RegionValue(features.shape[-1])
    net.load_state_dict(state)
    values = net.eval()(features)
    if not values.isfinite().all():
        raise ValueError('分配收益存在非有限值')
    active = (plans[:, 1:] != plans[:, :1]).any(2)
    # 保持原布局的相对收益恒为 0，同分时优先保留。
    choice = F.pad(values.masked_fill(~active, -torch.inf), (1, 0)).argmax(1)
    result = plans[torch.arange(len(plans)), choice]
    verify(plans[:, 0], result)
    return result, choice
