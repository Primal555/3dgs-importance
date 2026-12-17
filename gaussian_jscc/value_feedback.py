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
    def __init__(self, model, attr, scene, valid, draw, batch, decode_batch=None):
        super().__init__()
        for k in (1, 2, 3):
            raw, direct = deliver(model, attr, scene, valid.long()*k, draw, batch, clean=k == 1,
                                  decode_batch=decode_batch, encode_batch=decode_batch)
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
    if family in ('pair', 'support'):
        valid &= (valid.view_as(q).sum(1) >= 2).repeat_interleave(BLOCK)
    if family == 'region':
        # 另留一个 q3，保证五点集中和均匀发送时块增益与属性用量均相同。
        valid &= live
        eligible = (valid.view_as(q).sum(1) >= 6) & (q == 3).any(1)
        valid &= eligible.repeat_interleave(BLOCK)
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
    if family in ('pair', 'support', 'region'):
        b, j = divmod(i, BLOCK)
        dist = (data.xyz[b]-data.xyz[b, j]).square().sum(1)
        dist[~valid.view_as(q)[b]] = torch.inf
        if family == 'region':
            anchor = (q[b] == 3).nonzero().flatten()
            dist[anchor[dist[anchor].argmax()]] = torch.inf
            return (b*BLOCK+dist.topk(5, largest=False).indices).tolist()
        dist[j] = torch.inf
        ids.append(b*BLOCK+int(dist.argmin()))
    return ids


SINGLE = ((0,), (1,), (2,), (3,))
PAIR = ((0, 0), (1, 0), (0, 1), (1, 1), (1, 3), (3, 1))
SUPPORT = tuple((a, b) for b in (1, 3) for a in (0, 1, 2))
REGION = ((2, 2, 2, 2, 2), (3, 3, 1, 1, 1), (1, 1, 1, 3, 3))


def differences(actions, losses, n):
    """先对每次噪声作差，再独立计算各换档方向的置信度。"""
    result = []
    for i, origin in enumerate(actions):
        for j, target in enumerate(actions):
            changed = [k for k, (x, y) in enumerate(zip(origin, target)) if x != y]
            if len(changed) == 1:
                col = changed[0]
                tier = target[col]
                if origin[col] >= tier:
                    continue
            elif len(origin) == 5 and i < j:
                col, tier = None, target
            else:
                continue
            delta = (losses[:, i]-losses[:, j])*n
            mean = delta.mean(0)
            uncertainty = delta.std(0, unbiased=False)
            confidence = (mean.abs()/(mean.abs()+uncertainty+1.e-9)).clamp_min(.05)
            result.append((origin, col, tier, mean.float(), confidence.float()))
    return result


def actions_for(family):
    return {'pair': PAIR, 'support': SUPPORT, 'region': REGION,
            'boundary': SINGLE, 'error': SINGLE, 'reopen': SINGLE}[family]


@torch.no_grad()
def intervene(engine, ids, family):
    actions = actions_for(family)
    losses, costs = [], []
    q, scene = engine.q, engine.scene
    current = tuple(q.flatten()[ids].tolist())
    for layout in actions:
        alt = q.clone()
        alt.view(-1)[ids] = torch.tensor(layout)
        parts, uses = engine.measure(alt)
        losses.append(parts)
        costs.append(uses)
    if family == 'region' and len(set(costs)) != 1:
        raise ValueError('区域对照必须具有相同的整包复信道使用次数')
    measurements = torch.stack(losses, 1)
    if not measurements.isfinite().all():
        raise FloatingPointError('真实换档渲染失真异常')
    table = differences(actions, measurements, len(scene.raw))
    row = dict(ids=ids, ply_rows=scene.order[ids].tolist(), current=current, actions=actions,
               costs=costs, components=measurements.tolist(), draws=engine.draws, comparisons=len(table))
    if family == 'support':
        d = measurements @ measurements.new_tensor([1., 1/3, 1.])
        # 正数表示 B 从 q1 升至 q3 后，A 的该次升级收益减小。
        row['marginal_drop_by_draw'] = ((d[:, :2]-d[:, 1:3])-(d[:, 3:5]-d[:, 4:6])).tolist()
    return table, row


def examples(data, q, budget, ids, table):
    """每条监督共用原布局上下文。区域比较只约束联合收益，不臆分单点标签。"""
    block = ids[0]//BLOCK
    views, samples = {}, []
    for origin, col, tier, mean, confidence in table:
        if origin not in views:
            actual = q.clone()
            actual.view(-1)[ids] = torch.tensor(origin)
            layout = data.condition(actual, budget, 10.)
            views[origin] = tuple(x.clone() for x in data.batch(layout, slice(block, block+1), 'cpu'))
        if col is None:
            moves = [(i % BLOCK, a, b) for i, a, b in zip(ids, origin, tier) if a != b]
        else:
            moves = [(ids[col] % BLOCK, origin[col], tier)]
        samples.append((views[origin], moves, mean, confidence))
    return samples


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
    features, changes, target, weights = zip(*samples)
    packed = [torch.cat(x, 0).to(device) for x in zip(*[f[:5] for f in features])]
    packed.extend(torch.stack(x).to(device) for x in zip(*[f[5:] for f in features]))
    z = net(*packed)
    rows = [(i, *move) for i, moves in enumerate(changes) for move in moves]
    batch, ids, old, new = torch.tensor(rows, device=device).T
    parts = components(z[batch, ids])
    table = torch.stack((parts[:, :3], parts[:, 3:6], parts[:, 6:].expand(-1, 3)), -1)
    table = F.pad(table, (0, 0, 1, 0))
    ix = torch.arange(len(rows), device=device)
    change = table[ix, new]-table[ix, old]
    pred = z.new_zeros((len(samples), 3)).index_add_(0, batch, change)
    truth = torch.stack(target).to(device)
    w = torch.stack(weights).to(device)
    scale = pred.new_tensor([SCALES[0], SCALES[3], SCALES[-1]])
    error = F.smooth_l1_loss(torch.asinh(pred/scale), torch.asinh(truth/scale), reduction='none')
    value = pred@pred.new_tensor([1., 1/3, 1.])
    actual = truth@truth.new_tensor([1., 1/3, 1.])
    # 大代价的方向错误额外受罚。多次噪声判断不一致时降低监督权重。
    decision = F.softplus(-actual.sign()*(value/.01).asinh())*(actual.abs()/.01).clamp_max(3)
    return (w*error).mean()+.2*(decision*w.mean(1)).mean()
