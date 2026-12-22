"""实验 C。让当前档发送端通过实际带噪接收器，学习区分同点的多个源图状态。"""

import torch

from . import render_contrast as dual
from .data import to_raw
from .position_delivery import delivered_positions


@torch.no_grad()
def choose_points(scene, features, q, cameras, tier):
    """每个视角独立抽取一个当前档可见点，渲染时再排除被完全遮挡的变化。"""
    cams, visible = dual.visible_points(scene, features, cameras)
    eligible = visible & (q == tier)
    choice = torch.rand(eligible.shape, device=q.device).masked_fill_(~eligible, -1.)
    best, index = choice.flatten(1).max(1)
    valid = best >= 0
    index = index[valid]
    return [c for c, keep in zip(cams, valid.tolist()) if keep], index // q.size(1), index % q.size(1)


@torch.no_grad()
def candidates(ref, scene, features, q, indices, slots, cams):
    """同一个点的原态和四种单属性变化。幅度选择复用实验 A 的冻结参照。"""
    ref.set_scene_geometry(scene.geometry)
    fields = torch.arange(4, device=q.device).repeat(len(q), 1)
    fields[:, 3] += torch.randint(2, (len(q),), device=q.device)
    rows = torch.arange(len(q), device=q.device).repeat_interleave(4)
    xyz = delivered_positions(features[..., :3], q, ref.cfg)
    pairs = dual.field_pairs(ref, scene, features[rows], q[rows], xyz[rows], indices[rows],
                             slots[rows], fields.flatten(), cams)
    variants = pairs.changed.unflatten(0, (len(q), 4))
    states = torch.cat((features[:, None], variants), 1)
    return states, pairs.targets.unflatten(0, (len(q), 4)), fields, pairs.reference_distance


def decode_states(model, scene, states, tiers):
    """五种状态展开到不同批次行，各行独立加噪。解码器保持可导，由外层只取发送端梯度。"""
    features = states.flatten(0, 1)
    q = tiers.repeat_interleave(states.size(1), 0)
    with torch.no_grad():
        y = model.semantic.encode(features, q > 0)
    pred, _, _ = model.forward_cached(features, y, q, dual.DB)
    raw = to_raw(pred.flatten(0, 1), scene.geometry, model)
    return raw.reshape(*states.shape)


@torch.no_grad()
def templates(scene, cam, source, slot, targets):
    """只保存候选之间发生变化的像素。其他像素对所有候选的距离贡献相同。"""
    base = dual.image(source, cam, scene)
    images = [base]
    for row in targets:
        images.append(dual.image(source.index_copy(0, slot, row[None]), cam, scene))
    mask = torch.stack([x != base for x in images[1:]]).any(0)
    if not mask.any():
        return None
    refs = torch.stack([x[mask] for x in images])
    # 只有五行，逐行计算可避免展开整幅图的所有两两差值。
    energy = torch.stack([(refs-r).square().sum(1) for r in refs])
    positive = energy[energy > 0]
    if not positive.numel():
        return None
    temperature = positive.median().clamp_min(1.e-12)
    cost = (energy / temperature).sqrt().clamp_max(3.)
    return mask, refs, energy, temperature, cost


def competition(observed, truth, refs, energy, temperature, cost):
    """按源图代价加权错误候选的相对似然。源图相同的候选互不惩罚。"""
    # 直接展开 d_true - d_j，避免相减两个含有相同背景误差的大数。
    advantage = 2 * ((refs-refs[truth]) @ (observed-refs[truth])) - energy[truth]
    weights = cost[truth].clone()
    weights[truth] = 1.
    # 温度乘回损失，微小的源图差异也不会因除以很小的温度而主导梯度。
    loss = temperature * torch.logsumexp(advantage / temperature + weights.log(), 0)
    wrong = advantage.detach().argmax()
    return loss, torch.stack(((advantage.detach().max() > 0).float(), cost[truth, wrong]))


def render_gradients(scene, source, rows, slots, targets, tiers, cameras, blocks):
    """每次仅保留一张恢复图的反传工作区。其余点保持源场景状态。"""
    gradients = torch.zeros_like(blocks)
    stats = []
    losses = []
    for v, cam in enumerate(cameras):
        group = templates(scene, cam, source, slots[v:v+1], targets[v])
        if group is None:
            continue
        mask, refs, energy, temperature, cost = group
        active = tiers[v] > 0
        for i, block in enumerate(blocks[v]):
            raw = block[active].detach().requires_grad_()
            image = dual.image(source.index_copy(0, rows[v], raw), cam, scene)
            loss, scores = competition(image[mask], i, refs, energy, temperature, cost)
            gradients[v, i, active] = torch.autograd.grad(loss, raw)[0]
            losses.append(loss.detach())
            stats.append(scores)
            del image, loss
    if not losses:
        return None
    # 仅回传一次整批收发网络。梯度与逐图求损失后统一求均值相同。
    value = torch.stack(losses).mean()
    result = value + ((blocks-blocks.detach()) * gradients).sum() / len(losses)
    return result, torch.stack(stats)


def sender_competition(model, ref, scene, features, q, ids, cameras, layouts, metrics):
    cams, selected, slots = choose_points(scene, features, q, cameras, model.active_stage)
    metrics.update(samples=len(cams), visible_groups=0, observations=0)
    if not cams:
        return {}
    indices = ids[:, None] * ref.cfg.block_size + torch.arange(q.shape[1], device=q.device)
    source, remap = dual.retained_source(scene, indices, q, layouts)
    tiers = q[selected]
    states, targets, fields, distances = candidates(
        ref, scene, features[selected], tiers, indices[selected], slots, cams)
    blocks = decode_states(model, scene, states, tiers)
    rows = [remap[j[live > 0]] for j, live in zip(indices[selected], tiers)]
    locations = remap[indices[selected, slots]]
    metrics.update(views=[str(c.image_name) for c in cams], blocks=ids[selected].tolist(),
                   slots=slots.tolist(), fields=fields.tolist(), reference_median=float(distances.median()))
    out = render_gradients(scene, source, rows, locations, targets, tiers, cams, blocks)
    if out is None:
        return {}
    loss, stats = out
    miss, severity = stats.mean(0).tolist()
    metrics.update(visible_groups=len(stats)//states.size(1), observations=len(stats),
                   nearest_error=miss, mean_mistake_cost=severity)
    return dict(competition=loss)
