"""以 v2 分数为先验，给保留和两次增强分别定序，再按真实 JSCC 成本分配。"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .context_allocation_cost import _block_terms, _geometry
from .context_budget import prefix_uses
from .pointnet_context import gather
from .priority_panels import DRAWS, PANELS, halves
from .progressive_attribute_channel import THREE_RATES
from .sibling_geometry import BLOCK


def project(bids, valid, cap, keep=None):
    """按全场增量分数选择可支付的最长前缀。可冻结保留集合，仅开放增强层。"""
    if (valid.ndim != 2 or valid.size(1) != BLOCK or valid.dtype != torch.bool or not valid.any()
            or bids.shape != (*valid.shape, 3) or not bids[valid].isfinite().all()):
        raise ValueError('需要三个有效增量分数和原始点掩码')
    locked = keep is not None
    if locked and (keep.shape != valid.shape or keep.dtype != torch.bool or (keep & ~valid).any()
                   or not keep.any()):
        raise ValueError('固定保留集合无效')
    mask = keep if locked else valid
    ids = np.flatnonzero(mask.cpu().numpy())
    n = len(ids)
    # 低档先于高档，平分时再按原始 Morton 行。q0 没有机会占用孤立的增强层。
    score = bids.detach().cpu().numpy().reshape(-1, 3)[ids, int(locked):]
    order = np.argsort(-np.minimum.accumulate(score, axis=1).T.ravel(), kind='stable')
    tier = order//n + int(locked)
    rows = ids[order % n]
    block = rows//BLOCK
    # 只有某块的第一个该层增量会新增一次块增益。按层单独计费。
    _, first = np.unique(tier*len(valid)+block, return_index=True)
    step = np.diff(THREE_RATES)[tier]
    step[first] += 6
    cost = np.cumsum(step)
    if locked:
        counts = keep.sum(1).cpu().numpy()
        initial = int(sum(_geometry(_block_terms(counts).sum(0)).values())
                      + n*THREE_RATES[1]+6*np.count_nonzero(counts))
        if initial > cap:
            raise ValueError('预算不足以保持现有名单')
        cost += initial
    else:
        # 每次新增保留点可能触发坐标树重排。遍历全部前缀，不能在首次超限时停止。
        geometry, _ = prefix_uses(block[tier == 0])
        cost += geometry[np.cumsum(tier == 0)]
        initial = 0
    feasible = np.flatnonzero(cost <= cap)
    end = int(feasible[-1]+1) if len(feasible) else 0
    if not end and not locked:
        raise ValueError('预算不足以交付一个有效点')
    q = np.bincount(rows[:end], minlength=valid.numel()).reshape(valid.shape)
    if locked:
        q += keep.cpu().numpy()
    return torch.from_numpy(q), int(cost[end-1] if end else initial)


@torch.no_grad()
def sender_inputs(data, q, device, chunk=48):
    """对暂时被关闭的高斯也估计潜在读者。图和原始属性在发送端可见。"""
    if q.shape != data.valid.shape or q[~data.valid].any() or (q < 0).any() or (q > 3).any():
        raise ValueError('特征提取布局无效')
    result = []
    for i in range(0, len(q), chunk):
        sl = slice(i, i+chunk)
        local = data.batch(sl, device)
        tier = q[sl].to(device)
        ids, weights = local.ids, local.edges
        adjacent = gather(tier, ids)
        y = F.normalize(local.points[..., 59:], dim=2)
        similarity = (y[:, :, None]*gather(y, ids)).sum(-1)
        mass = (weights*(adjacent > 0)).sum(-1)
        # 邻居读取已删点的份额按它重新出现时的分母计算。
        opportunity = weights/(mass[..., None]+weights*(adjacent == 0)).clamp_min(1.e-6)
        n = local.valid.sum(1).clamp_min(1)
        stats = []
        for k in (1, 2, 3):
            support = weights*(adjacent == k)
            read = opportunity*(tier == k)[..., None]
            readers = torch.zeros_like(mass).scatter_add_(1, ids.flatten(1), read.flatten(1))
            fraction = (tier == k).sum(1)/n
            stats.extend([support.sum(2)/mass.clamp_min(1.e-6),
                          (similarity*support).sum(2)/mass.clamp_min(1.e-6),
                          readers.log1p(), fraction[:, None].expand_as(mass)])
        row = torch.cat((local.points, torch.stack(stats, -1)), dim=2)
        result.append(row.masked_fill(~local.valid[..., None], 0.).cpu())
    return torch.cat(result)


class AllocationDelta(nn.Module):
    """零初始化。保留头允许远离原门槛的点重新进入，两个增强头仅做有界修正。"""
    def __init__(self, dim, radius):
        super().__init__()
        if not radius > 0:
            raise ValueError('修正尺度无效')
        self.register_buffer('center', torch.zeros(dim))
        self.register_buffer('scale', torch.ones(dim))
        self.register_buffer('radius', torch.tensor(float(radius)))
        self.net = nn.Sequential(nn.Linear(dim, 256), nn.LayerNorm(256), nn.SiLU(),
                                 nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        y = self.net(((x-self.center)/self.scale).clamp(-6, 6))
        return self.radius*torch.cat((y[..., :1], y[..., 1:].tanh()), -1)


def shadow_pairs(base, valid, bids, shadow):
    """每个 q0 都与一个保留点比较，三个条件档位同时参与，照片保持项只计一次。"""
    if shadow.shape != (*base.shape, PANELS, 7) or not shadow.isfinite().all():
        raise ValueError('全点重开监督不完整')
    zero = (valid & (base == 0)).flatten().nonzero().flatten()
    kept = (base > 0).flatten().nonzero().flatten()
    if not len(kept) or not len(zero):
        raise ValueError('重开训练需要两种保留状态')
    # 同块最接近删除门槛的保留点。空块在全场门槛处寻找参照。
    score = bids[..., 0].masked_fill(base == 0, torch.inf)
    row = zero//BLOCK
    value, col = score.min(1)
    mate = torch.where(value[row].isfinite(), row*BLOCK+col[row], score.flatten().argmin())
    raw = shadow.flatten(0, 1).double()
    utility = (raw[..., :3]+raw[..., 3:6]/3).mean(-1)+raw[..., 6]
    return torch.stack((zero, mate, torch.zeros_like(zero)), 1), utility[zero]-utility[mate]


def supervision(base, valid, bids, feedback, radius, *, return_groups=False):
    pair = feedback['pairs']
    a, b, k = pair.T
    if (not torch.equal(base.flatten()[a], k) or not torch.equal(base.flatten()[b], k+1)
            or not valid.flatten()[a].all() or not valid.flatten()[b].all() or feedback['direct'][k > 0].any()):
        raise ValueError('训练点对与原始名单不符')
    # 固定保留集合时照片项抵消，重开则使用同一相机组实际重编码的直解差。
    raw = feedback['channel'] + feedback['direct'].repeat_interleave(DRAWS, 1)
    u, v = halves(raw)
    mean = (u+v)*.5
    agreement = (2*u*v).clamp_min(0)/(u.square()+v.square()).clamp_min(1.e-40)
    stderr = (raw.reshape(-1, PANELS, DRAWS).var(2).mean(1)/(PANELS*DRAWS)).sqrt()
    conf = agreement*mean.abs()/(mean.abs()+stderr).clamp_min(1.e-20)
    recovery, approx = shadow_pairs(base, valid, bids, feedback['shadow'])
    # 全点的一阶反馈只承担辅助排序。对不同相机组给出相反判断的点退回原先的偏好。
    avg = approx.mean(1)
    reliable = (approx.amin(1)*approx.amax(1) > 0).double()
    confidence = reliable*avg.abs()/(avg.abs()+approx.std(1)).clamp_min(1.e-20)
    pairs = torch.cat((pair, recovery))
    change = torch.cat((mean, avg))
    confidence = torch.cat((conf, confidence))
    i, j, h = pairs.T
    values = bids.reshape(-1, 3)
    gap = (values[i, h]-values[j, h])/radius
    prior = gap.sigmoid()
    target = prior+confidence*((change > 0).double()-prior)
    group = torch.cat((k, torch.full_like(avg, 3, dtype=torch.long)))
    weight = torch.zeros_like(change)
    # 三类真实干预等权，全点辅助的总权重为一类真实干预的 1/4。
    for t, total in enumerate((1., 1., 1., .25)):
        take = (group == t) & (change != 0) & ((h == 0) | (gap.abs() < 2))
        if not take.any():
            if t == 3:
                continue
            raise ValueError('某类真实干预缺少有效样本')
        s = change[take].abs()
        w = (s/s.mean()).clamp_max(4).sqrt()
        weight[take] = total*w/w.sum()
    active = weight > 0
    stats = dict(real=torch.bincount(k, minlength=3).tolist(), shadow=len(recovery),
                 shadow_nonzero=int((avg != 0).sum()), active=int(active.sum()),
                 agreement=[float((u[k == t]*v[k == t] > 0).double().mean()) for t in range(3)])
    labels = pairs[active], gap[active].float(), target[active].float(), weight[active].float()
    if return_groups:
        return labels, stats, group[active]
    return labels, stats


@torch.enable_grad()
def fit(data, radius, seed, device, epochs):
    """特征只上传一次，配对监督始终通过原始扁平行号索引。"""
    torch.manual_seed(seed)
    x = torch.cat([features.flatten(0, 1) for features, _, _ in data]).to(device)
    valid = torch.cat([mask.flatten() for _, mask, _ in data]).to(device)
    rows, offset = [], 0
    for _, mask, (p, gap, y, w) in data:
        p = p.clone()
        p[:, :2] += offset
        rows.append((p, gap, y, w/w.sum()))
        offset += mask.numel()
    pairs, gap, y, w = [torch.cat(t).to(device) for t in zip(*rows)]
    w = w/w.mean()
    net = AllocationDelta(x.size(-1), radius).to(device)
    net.center.copy_(x[valid].mean(0))
    net.scale.copy_(x[valid].std(0).clamp_min(.001))
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    train_pairs(net, opt, x, pairs, gap, y, w, epochs)
    return net.eval()


@torch.enable_grad()
def train_pairs(net, opt, x, pairs, gap, y, w, epochs):
    """每轮可更新监督，网络和优化器沿用上一轮的状态。"""
    net.train()
    device = x.device
    history = []
    for epoch in range(epochs):
        losses = []
        for idx in torch.randperm(len(pairs), device=device).split(2048):
            item = pairs[idx]
            out = net(x[item[:, :2]])/net.radius
            delta = out.gather(2, item[:, 2, None, None].expand(-1, 2, 1)).squeeze(2)
            logits = gap[idx]+delta[:, 0]-delta[:, 1]
            error = F.binary_cross_entropy_with_logits(logits, y[idx], reduction='none')
            loss = ((error+.025*delta.square().mean(1))*w[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
        if (epoch+1) % 5 == 0:
            print('epoch', epoch+1, 'loss', history[-1], flush=True)
    net.eval()
    return history


@torch.no_grad()
def allocate(net, x, bids, valid, base, cap, gaps, *, joint_only=False):
    device = net.radius.device
    delta = torch.cat([net(batch.to(device)).cpu() for batch in x.split(64)])
    # 两代网络均只学习了同一增量内的分差。把每个增量无监督的整体偏移消掉，
    # 保留原先由整场渲染标定的两个门槛间隔。
    a, b = gaps
    if not (np.isfinite(gaps).all() and a >= 0 and b >= 0):
        raise ValueError('需要两个非负的升档门槛间距')
    shared = bids[..., :1]-bids.new_tensor([0., a, a+b])
    correction = bids-shared+delta
    adjusted = shared+correction-correction[valid].double().mean(0)
    joint = project(adjusted, valid, cap)
    if joint_only:
        return dict(joint=joint, adjusted=adjusted)
    across = project(adjusted, valid, cap, keep=base > 0)
    return dict(across=across, joint=joint)
