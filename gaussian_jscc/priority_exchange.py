"""全场预算下的三种增量报价。推理只使用发送端可见的高斯、邻域、当前名单和链路条件。"""
import torch
from torch import nn
from torch.nn import functional as F

from .priority_reallocation import allocate, project, sender_inputs


class ExchangePolicy(nn.Module):
    """学习保留、升 q2、升 q3 的相对价值。全场以保留为参照，只需两个自由度。"""
    def __init__(self, feature_dim, radius):
        super().__init__()
        if radius <= 0:
            raise ValueError('需要正的报价尺度')
        self.register_buffer('radius', torch.tensor(float(radius)))
        # 点输入附带上一次的档位、三个增量到门槛的距离。
        dim = feature_dim+4+3
        # 块和场景均使用有效点的均值、标准差、预算和信噪比。编码器共享。
        self.pool = nn.Sequential(nn.Linear(2*dim+2, 128), nn.LayerNorm(128), nn.SiLU(),
                                  nn.Linear(128, 64), nn.SiLU())
        self.point = nn.Sequential(nn.Linear(dim+64, 256), nn.LayerNorm(256), nn.SiLU(),
                                   nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 3, bias=False))
        self.region = nn.Linear(64, 3, bias=False)
        self.scene = nn.Linear(64, 2)
        for head in (self.point[-1], self.region, self.scene):
            nn.init.zeros_(head.weight)
        nn.init.zeros_(self.scene.bias)

    def context(self, summary, mass, owner=None):
        """多个场景可并行编码。归一和汇总各自独立，场景编号仅用于索引。"""
        code = self.pool(summary)
        if owner is None:
            owner = torch.zeros(len(mass), dtype=torch.long, device=mass.device)
            mass = mass.view(1, -1)
        regional = code[:len(owner)]
        centered = regional-(mass @ regional)[owner]
        # 同增量交换会抵消全场项。只有跨增量的等价交换能够决定这两个值。
        price = F.pad(self.scene(code[len(owner):]).tanh(), (1, 0))
        return regional, self.region(centered)+price[owner]

    def score(self, point, block, context):
        regional, offset = context
        return self.point(torch.cat((point, regional[block]), 1))+offset[block]

    def forward(self, point, block, summary, mass, owner=None):
        """point 为任意有效行，block 是原始块号。抽样和整场推理共用完整的区域统计。"""
        return self.score(point, block, self.context(summary, mass, owner))


class SeparatedExchange(ExchangePolicy):
    """点与区域只学习增量内排序。两个独立的场景网络分别对应两种等成本交换。"""
    def __init__(self, feature_dim, radius):
        super().__init__(feature_dim, radius)
        self.scene = nn.ModuleList([
            nn.Sequential(nn.Linear(self.pool[0].in_features, 64), nn.LayerNorm(64), nn.SiLU(),
                          nn.Linear(64, 1)) for _ in range(2)])
        for head in self.scene:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def context(self, summary, mass, owner=None):
        # 局部反馈只会比较同一增量的两侧，区域也只在本场景内竞争。
        n = len(mass) if owner is None else len(owner)
        regional = self.pool(summary[:n])
        center = mass @ regional
        return regional, self.region(regional-(center if owner is None else center[owner]))

    def controls(self, summary):
        return torch.cat([head(summary) for head in self.scene], -1).tanh()

    @staticmethod
    def prices(controls):
        # 新保留 2 点花 40，降一次 q2 和一次 q3 省 16+24。
        # 升 3 个 q2 与降 2 个 q3 各为 48。以保留价为零点，解两条独立方程。
        keep, upgrade = controls.unbind(-1)
        return torch.stack((torch.zeros_like(keep), -keep+.6*upgrade, -keep-.4*upgrade), -1)

    def combine(self, local, valid, summary):
        # 中心必须从整场有效点计算。按分片或抽样点估计会改变跨区域分配。
        delta = local.double()-local[valid].double().mean(0)
        price = self.prices(self.controls(summary[-1:])).cpu()
        return (delta+price).masked_fill(~valid[..., None], 0.)


@torch.no_grad()
def describe(x, valid, context, frozen, prior, percent, snr):
    """整个场景只用一道共同的基准价，保留三种增量之间的分差。"""
    if (context.shape != valid.shape or context[~valid].any() or frozen.shape != (*valid.shape, 3)
            or not 0 < percent <= 100 or not torch.isfinite(frozen[valid]).all()):
        raise ValueError('档位、预算或原始报价无效')
    center, scale = prior.center.cpu(), prior.scale.cpu()
    radius = float(prior.radius)
    if not (scale > 0).all():
        raise ValueError('输入标准差无效')
    # 取已接受增量中的最低价，先验门槛仅作为发送端特征。
    selected = context[..., None] > torch.arange(3)
    cutoff = frozen.masked_fill(~selected, torch.inf).amin()
    if not cutoff.isfinite():
        raise ValueError('当前布局没有保留点')
    n = valid.sum(1).float()
    if not (n > 0).all():
        raise ValueError('出现整块填充行')
    rows, sums, squares = [], [], []
    for sl in range(0, len(x), 256):
        part = slice(sl, sl+256)
        feature = torch.cat((((x[part]-center)/scale).clamp(-6, 6),
                             F.one_hot(context[part], 4).float(),
                             ((frozen[part]-cutoff)/radius).float().clamp(-6, 6)), -1)
        feature.masked_fill_(~valid[part, :, None], 0.)
        rows.append(feature)
        sums.append(feature.sum(1))
        squares.append(feature.square().sum(1))

    def total(v):
        return torch.cat((v, v.sum(0, keepdim=True)))

    count = total(n)[:, None]
    mean = total(torch.cat(sums))/count
    std = (total(torch.cat(squares))/count-mean.square()).clamp_min(0.).sqrt()
    conditions = mean.new_tensor([percent/100., snr/10.]).expand(len(mean), 2)
    return dict(x=torch.cat(rows), summary=torch.cat((mean, std, conditions), 1), mass=n/n.sum(), valid=valid)


@torch.no_grad()
def quote(net, features, chunk):
    device = net.radius.device
    x = features['x']
    summary, mass = (features[k].to(device) for k in ('summary', 'mass'))
    context = net.context(summary, mass)
    result = []
    for start in range(0, len(x), chunk):
        part = x[start:start+chunk]
        block = torch.arange(start, start+len(part), device=device).repeat_interleave(x.size(1))
        out = net.score(part.flatten(0, 1).to(device), block, context)
        result.append(out.view(*part.shape[:2], 3).cpu())
    local = torch.cat(result)
    if isinstance(net, SeparatedExchange):
        return net.combine(local, features['valid'], summary)
    return local


@torch.no_grad()
def decisions(net, prior, data, base, bids, cap, gaps, percent, snr, chunk):
    """第 2 遍重建邻域和所有统计。两遍均从冻结先验重新报价，避免重复叠加修正。"""
    context = base
    result = {}
    for key in ('first', 'second'):
        x = sender_inputs(data, context, prior.radius.device, chunk=chunk)
        old = allocate(prior, x, bids, data.valid, context, cap, gaps, joint_only=True)
        frozen = old['adjusted']
        features = describe(x, data.valid, context, frozen, prior, percent, snr)
        delta = quote(net, features, chunk)
        if not delta.isfinite().all():
            raise FloatingPointError('分配器输出出现非有限值')
        adjusted = frozen+delta*float(net.radius)
        layout = old['joint'] if not delta.any() else project(adjusted, data.valid, cap)
        result[key] = layout
        context = layout[0]
        if key == 'first':
            del x, features, old, adjusted
    return result, features, frozen, adjusted
