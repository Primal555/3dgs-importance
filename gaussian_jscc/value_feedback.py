"""整场收发后的全点存在梯度、单点四档与相邻双点干预。"""
import torch
from torch.nn import functional as F

from .context_allocation_cost import AllocationUses
from .context_joint_experiment import deliver
from .context_keep import original_order
from .context_keep_experiment import photo
from .pair_frame import source_order
from .rendering import render
from .sibling_geometry import BLOCK
from .value_allocator import SCALES, components, gains


def restore_rows(q, received, direct):
    """带噪点在配对包顺序，旁路点在压紧的 Morton 顺序，恢复到同一个带空洞的索引。"""
    order = source_order(q.flatten().numpy())[0]
    selected = torch.as_tensor(order, device=received.device)
    live = q.flatten().to(received.device) > 0
    if len(selected) != len(received) or len(direct) != len(received):
        raise ValueError('恢复行号与收包点数不一致')
    channel = received.new_zeros((q.numel(), received.size(1)))
    clean = torch.zeros_like(channel)
    channel[selected] = received
    clean[live] = direct
    return channel, clean


def draw_image(raw, camera, ref, gate=None):
    return render(raw, camera, ref.degree, ref.white_background, existence=gate)


def dense_labels(scene, q, actual, uniform, cameras, ref, objective, rng, folds=4):
    """每个相机只隐藏一组。影子点以零门控查询渲染导数，绝不进入真实收包。"""
    if len(cameras) < folds:
        raise ValueError('每个掩码至少需要一个视角')
    base, direct = restore_rows(q, *actual)
    n, device = len(scene.raw), base.device
    selected = (torch.randperm(n, generator=rng) % folds).to(device)
    live = q.flatten()[:n].to(device) > 0
    levels = q.flatten()[:n].to(device)
    output = base.new_zeros((q.numel(), 7))
    for fold in range(folds):
        missing = selected == fold
        background = (~missing) & live
        size = int(missing.sum())
        # 当前已经发出的档位用本轮实际收包，其他档的全保留重建只提供一阶估计。
        shadow = [torch.where((levels[missing] == k+1)[:, None], base[:n][missing], x[missing])
                  for k, x in enumerate(uniform)]
        cloud = torch.cat([base[:n][background], *shadow])
        clean = torch.cat([direct[:n][background], uniform.clean[missing]])
        clean[-size:] = torch.where(live[missing, None], direct[:n][missing], clean[-size:])
        gate = cloud.new_ones(len(cloud))
        gate[-3*size:] = 0
        gate.requires_grad_()
        visible = gate[:len(clean)].detach().clone().requires_grad_()
        sums = output.new_zeros((size, 7))
        for camera in cameras[fold::folds]:
            image = draw_image(cloud, camera, ref, gate)
            m, s = objective.components(image, ref.get(camera, device))
            for j, loss in enumerate((m, s)):
                g, = torch.autograd.grad(loss, gate, retain_graph=j == 0)
                sums[:, 3*j:3*j+3] -= g[-3*size:].view(3, size).T
            im = draw_image(clean, camera, ref, visible)
            error = (im.double()-photo(camera, device).double()).square().mean()
            grad, = torch.autograd.grad(error, visible)
            sums[:, 6] -= grad[-size:]
        output[:n][missing] = sums*(n/len(cameras[fold::folds]))
    if not output.isfinite().all() or not output.any():
        raise FloatingPointError('无有效渲染反馈')
    return output.view(*q.shape, 7).cpu()


class Predictions(list):
    """全保留时三次正档重建共享一个纯语义输出。"""
    def __init__(self, model, attr, scene, valid, draw, batch):
        super().__init__()
        for k in (1, 2, 3):
            raw, direct = deliver(model, attr, scene, valid.long()*k, draw, batch, clean=k == 1)
            if k == 1:
                self.clean = direct
            self.append(raw)


@torch.no_grad()
def distortion(raw, direct, cameras, ref, objective):
    parts = []
    for camera in cameras:
        rgb = draw_image(raw, camera, ref)
        terms = objective.components(rgb, ref.get(camera, raw.device))
        bypass = draw_image(direct, camera, ref)
        mse = (bypass.double()-photo(camera, raw.device).double()).square().mean()
        parts.append(torch.cat((terms, mse.view(1))))
    return torch.stack(parts).mean(0).cpu()


def choose_probe(data, q, values, labels, scene, price, family, rng, used):
    valid = data.valid.flatten().clone()
    if used:
        valid[list(used)] = False
    live = q.flatten() > 0
    if family == 'reopen' and (valid & ~live).any():
        valid &= ~live
    if family == 'pair':
        valid &= (data.valid.sum(1) >= 2).repeat_interleave(BLOCK)
    rows = torch.where(valid)[0]
    if not len(rows):
        raise ValueError('干预缺少有效候选')
    if family == 'boundary':
        delta = AllocationUses(scene, original_order(scene, q), 3).changes(scene.order[rows.numpy()])
        costs = torch.from_numpy(delta[:, 1:]-delta[:, :1]).float()
        gaps = (values.flatten(0, 1)[rows]-price*costs).amax(1).abs()
        rows = rows[gaps.topk(min(512, len(rows)), largest=False).indices]
    if family == 'error':
        err = (values-gains(labels)).abs().amax(2).flatten()[rows]
        rows = rows[err.topk(min(1024, len(rows))).indices]
    i = int(rows[torch.randint(len(rows), (1,), generator=rng)])
    ids = [i]
    if family == 'pair':
        b, j = divmod(i, BLOCK)
        dist = (data.xyz[b]-data.xyz[b, j]).square().sum(1)
        dist[~data.valid[b]] = torch.inf
        dist[j] = torch.inf
        ids.append(b*BLOCK+int(dist.argmin()))
    return ids


SINGLE = ((0,), (1,), (2,), (3,))
PAIR = ((0, 0), (1, 0), (0, 1), (1, 1), (1, 3), (3, 1))


def differences(actions, losses, n):
    """只标注另一个点状态一致的动作。共用同一 q0 参照计算各正档差值。"""
    result = []
    for row, origin in enumerate(actions):
        for col, a in enumerate(origin):
            if a:
                continue
            for k in (1, 2, 3):
                target = list(origin)
                target[col] = k
                if tuple(target) not in actions:
                    continue
                delta = (losses[:, row]-losses[:, actions.index(tuple(target))])*n
                mean = delta.mean(0)
                uncertainty = delta.std(0, unbiased=False)
                confidence = (mean.abs()/(mean.abs()+uncertainty+1.e-9)).clamp_min(.05)
                result.append((origin, col, k, mean.float(), confidence.float()))
    return result


@torch.no_grad()
def intervene(model, attr, scene, q, ids, draws, batch, cameras, ref, objective, base):
    """每个变体重跑整包，包含坐标树、邻居、语义和块功率。噪声用原属性槽及对应坐标流槽配对。"""
    actions = SINGLE if len(ids) == 1 else PAIR
    losses, costs = [], []
    current = tuple(q.flatten()[ids].tolist())
    for layout in actions:
        alt = q.clone()
        alt.view(-1)[ids] = torch.tensor(layout)
        costs.append(sum(AllocationUses(scene, original_order(scene, alt), 3).fields.values()))
        parts = []
        for i, seed in enumerate(draws):
            if layout == current and not i:
                parts.append(base)
            else:
                received, direct = deliver(model, attr, scene, alt, seed, batch, clean=True)
                parts.append(distortion(received, direct, cameras, ref, objective))
                del received, direct
        losses.append(torch.stack(parts))
    measurements = torch.stack(losses, 1)
    if not measurements.isfinite().all():
        raise FloatingPointError('真实换档渲染失真异常')
    table = differences(actions, measurements, len(scene.raw))
    row = dict(ids=ids, ply_rows=scene.order[ids].tolist(), current=current, actions=actions,
               costs=costs, components=measurements.tolist(), draws=draws)
    return table, row


def examples(data, q, budget, ids, table):
    """保留一块局部输入及干预时的上下文，供跨场景短期回放。"""
    block = ids[0]//BLOCK
    views = {}
    examples = []
    for origin, col, tier, mean, confidence in table:
        if origin not in views:
            actual = q.clone()
            actual.view(-1)[ids] = torch.tensor(origin)
            layout = data.condition(actual, budget, 10.)
            views[origin] = tuple(x.clone() for x in data.batch(layout, slice(block, block+1), 'cpu'))
        examples.append((views[origin], ids[col] % BLOCK, tier, mean, confidence))
    return examples


def compare_loss(pred, target):
    # 收益直接跨块比较。额外比较同一点的相邻正档，保留差值方向。
    def rank(x, y):
        weight = y.abs().clamp_max(3.)
        return (F.softplus(-x*y.sign())*weight).sum()/weight.sum().clamp_min(1.)
    shift = max(1, len(pred)//2)
    return .5*(rank(pred-pred.roll(shift, 0), target-target.roll(shift, 0))
               + rank(pred.diff(dim=-1), target.diff(dim=-1)))


def dense_loss(encoded, target, valid):
    z, y = encoded[valid], target[valid]
    scale = y.new_tensor(SCALES)
    t = torch.asinh(y/scale)
    numeric = F.smooth_l1_loss(z, t)
    utility = torch.asinh(gains(components(z))/.01)
    gold = torch.asinh(gains(y)/.01)
    rank = compare_loss(utility, gold)
    return numeric+.2*rank


def replay_loss(net, samples, device):
    features, ids, tiers, target, weights = zip(*samples)
    packed = [torch.cat(x, 0).to(device) for x in zip(*[f[:5] for f in features])]
    # 不同场景和预算的全局条件分别进入共享网络。
    packed.extend(torch.stack(x).to(device) for x in zip(*[f[5:] for f in features]))
    z = net(*packed)
    row = torch.arange(len(samples), device=device)
    k = torch.tensor(tiers, device=device)-1
    z = z[row, torch.tensor(ids, device=device)]
    pred = torch.stack((z[row, k], z[row, k+3], z[:, 6]), 1)
    truth = torch.stack(target).to(device)
    w = torch.stack(weights).to(device)
    scale = pred.new_tensor([SCALES[0], SCALES[3], SCALES[-1]])
    error = F.smooth_l1_loss(pred, torch.asinh(truth/scale), reduction='none')
    value = (pred.clamp(-10, 10).sinh()*scale)@pred.new_tensor([1., 1/3, 1.])
    actual = truth@truth.new_tensor([1., 1/3, 1.])
    # 大代价的方向错误额外受罚。多次噪声判断不一致时降低监督权重。
    decision = F.softplus(-actual.sign()*(value/.01).asinh())*(actual.abs()/.01).clamp_max(3)
    return (w*error).mean()+.2*(decision*w.mean(1)).mean()
