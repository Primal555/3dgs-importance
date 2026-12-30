"""Fixed layout sampling and clean targets for the channel-only neighborhood experiment."""
import torch
from .position_delivery import delivered_positions


def context_visits(noisy, finite):
    """Per scene: keep every single-tier visit; add one layout per four visits of each condition."""
    result = []
    counts = [0, 0]
    total = noisy + finite
    for i in range(1, total+1):
        clean = i*finite//total > (i-1)*finite//total
        counts[clean] += 1
        result.append((clean, False))
        if counts[clean] % 4 == 0:
            result.append((clean, True))
    return result


def sample_layout(features, active, tier, span, generator, *, retain_all=False):
    """Original Morton blocks; independent/clustered holes, isolated points, and scarce donors."""
    # CPU RNG keeps layout sampling independent of channel noise and render replay.
    active = active.cpu()
    blocks, points = active.shape
    draws = torch.rand(blocks, points, 4, generator=generator)
    pattern = (draws[:, :1, 0]*6).long()
    anchor = draws[..., 1].masked_fill(~active, -1).argmax(-1)
    rows = torch.arange(blocks)
    coords = features[..., :3].cpu() * (span.cpu()/span.max().cpu())
    distance = (coords - coords[rows, anchor][:, None]).square().sum(-1)
    rank = distance.masked_fill(~active, torch.inf).argsort(1).argsort(1)
    count = active.sum(1, keepdim=True)
    kept = draws[..., 2] >= .18
    kept = torch.where(pattern == 1, rank >= (count*.2).long(), kept)
    if tier == 1:
        kept = torch.where(draws[:, :1, 0] < 1/64, rank == 0, kept)
    else:
        kept = kept | ((pattern == 3) & (rank == 1))
    levels = (draws[..., 3]*tier).long()+1
    # A single high donor among low points, or a low donor surrounded by high points.
    levels = torch.where(pattern == 2, torch.ones_like(levels), levels)
    levels = torch.where(pattern == 3, torch.full_like(levels, tier), levels)
    levels = torch.where((pattern == 3) & (rank == 1), 1, levels)
    levels = torch.where((pattern == 4) & (rank < (count*.3).long()), tier, levels)
    # 诊断时保留同一次抽样的档位，只关闭删点。填充槽始终为零。
    q = levels.masked_fill(~(active if retain_all else kept & active), 0)
    # Keep the anchor for the current layer without filling the center of a cluster hole.
    fallback = distance.masked_fill(~active, -1).argmax(-1)
    selected = torch.where(pattern[:, 0] == 1, fallback, anchor)
    q[rows, selected] = torch.where(active[rows, selected], tier, 0)
    return q


def scene_layout(scene, tier, seed, *, retain_all=False):
    generator = torch.Generator().manual_seed(seed)
    return [sample_layout(f, ids >= 0, tier, scene.geometry.span, generator, retain_all=retain_all)
            for f, ids in zip(scene.groups, scene.group_ids)]


@torch.no_grad()
def masked_batch(model, data, q, *, local_response=False):
    """A q0 changes the semantic spatial context and its clean response teacher together."""
    device = next(model.parameters()).device
    features = data[..., :59].to(device)
    q = q.to(device)
    y = model.semantic.encode(features, q > 0)
    parts = [features, y]
    if local_response:
        side = delivered_positions(features[..., :3], q, model.cfg)
        parts.append(model.semantic.decode(y, q > 0, side))
    return torch.cat(parts, -1).to(data.device)
