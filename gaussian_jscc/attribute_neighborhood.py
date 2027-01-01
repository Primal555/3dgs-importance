"""Progressive, attribute-specific context on the coordinates in the packet."""
from dataclasses import dataclass

import torch
from torch import nn

from .pointnet_context import gather, metric_coordinates
from .semantic_attribute_codec import PRIVATE_ONLY, SPLIT128_LAYOUTS
from .tier_messages import MODE, WIDTH, TierMessages


MESSAGE_WIDTHS = {'scalar12': 12, 'scalar32': 32, 'vector12': 12, MODE: WIDTH}


@dataclass
class Neighborhood:
    ids: torch.Tensor
    valid: torch.Tensor
    position: torch.Tensor
    planes: object = None
    surface_edges: torch.Tensor = None


@torch.no_grad()
def neighborhood(search, xyz, active):
    ids, valid, relative = search.neighborhood(xyz, active)
    self_ids = torch.arange(active.shape[1], device=active.device)[None, :, None]
    valid = valid & (ids != self_ids)
    coords = metric_coordinates(xyz, search.scene_span, active)
    distance = (gather(coords, ids) - coords[:, :, None]).norm(dim=-1)
    nearest = distance.masked_fill(~valid | (distance <= 1e-8), torch.inf).amin(-1)
    spacing = nearest.masked_fill(~nearest.isfinite(), torch.nan).nanmedian(-1).values
    spacing = spacing.nan_to_num(nan=1e-6).clamp_min(1e-6)
    gap = torch.log1p(distance / spacing[:, None, None])
    return Neighborhood(ids, valid, torch.cat((relative, gap[..., None]), -1))


class LowTierModulation(nn.Module):
    """低档邻居只能调制接收点自己的新增量。两个无偏置投影保证零增量仍为零。"""
    def __init__(self, width, hidden):
        super().__init__()
        self.increment = nn.Linear(width, hidden, bias=False)
        self.condition = nn.Linear(2*hidden+1, hidden)
        self.output = nn.Linear(hidden, width, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, previous, increment, context, sigma):
        modulation = self.condition(torch.cat((previous, context, sigma), -1)).tanh()
        return self.output(self.increment(increment) * modulation)


class AttributeMessages(nn.Module):
    """Match at the common prefix, read delivered values, gate the entire residual."""

    def __init__(self, width, hidden, planned_layout=False, *, vector=False):
        super().__init__()
        self.query = nn.Linear(width, hidden, bias=False)
        self.key = nn.Linear(width, hidden, bias=False)
        self.value = nn.Linear(2*width, hidden)
        self.position = nn.Linear(5, hidden)
        self.score = nn.Linear(hidden + 2, 1)
        self.gate = nn.Linear(2*hidden + 2, 1)
        self.output = nn.Linear(hidden, width, bias=False)
        self.tier_embedding = nn.Parameter(torch.zeros(4, hidden)) if planned_layout else None
        nn.init.zeros_(self.output.weight)
        self.channel_score = None
        self.low_modulation = None
        if vector:
            # Keep the initial scalar scores and the RNG stream for every other group.
            with torch.random.fork_rng(devices=[]):
                self.channel_score = nn.Linear(2*hidden + 2, hidden, bias=False)
                nn.init.zeros_(self.channel_score.weight)

    def forward(self, states, tiers, donor_tiers, graph, valid, noise_std, layout=None, *, lower=None):
        common = tiers[..., None].minimum(donor_tiers)
        agreement = torch.zeros_like(common, dtype=states[0].dtype)
        affinity = None
        for level, state in enumerate(states, 1):
            query = self.query(state)[:, :, None]
            key = gather(self.key(state), graph.ids)
            product = query * key
            match = product.sum(-1) / (key.shape[-1]**.5)
            agreement = torch.where(common == level, match, agreement)
            if self.channel_score is not None:
                if affinity is None:
                    affinity = torch.zeros_like(product)
                affinity = torch.where((common == level)[..., None], product, affinity)
        # Diagnostic caps apply on individual edges; the donor's own decode stays intact.
        values = None
        for level, state in enumerate(states, 1):
            value = self.value(torch.cat((states[0], state - states[0]), -1))
            candidates = gather(value, graph.ids)
            if values is None:
                values = torch.zeros_like(candidates)
            values = torch.where((donor_tiers == level)[..., None], candidates, values)
        relative = self.position(graph.position)
        if layout is not None:
            own_plan, donor_plan = layout
            relative = relative + (self.tier_embedding[donor_plan] - self.tier_embedding[own_plan][:, :, None])
        edge = torch.cat((relative, common[..., None] / 3., donor_tiers[..., None] / 3.), -1)
        logits = agreement + self.score(edge).squeeze(-1)
        extra = None
        if lower is not None:
            # 两组边独立归一化，防止低档通过分母或门控间接写入同档消息。
            valid = valid & ~lower
            low_weights = logits.masked_fill(~lower, torch.finfo(logits.dtype).min).softmax(-1) * lower
            context_low = (low_weights[..., None] * (values + relative)).sum(2)
            extra = self.low_modulation(self.query(states[-2]), states[-1]-states[-2], context_low,
                                        context_low.new_full((*tiers.shape, 1), noise_std))
            extra = extra.masked_fill(~lower.any(-1, keepdim=True), 0.)
        if self.channel_score is None:
            weights = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(-1) * valid
            weights = weights[..., None]
        else:
            # Each channel redistributes the shared score across the same available neighbors.
            delta = self.channel_score(torch.cat((affinity, edge), -1))
            scores = logits[..., None] + (delta - delta.mean(-1, keepdim=True))
            mask = valid[..., None]
            weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-2) * mask
        context = (weights * (values + relative)).sum(2)
        own = self.query(states[-1])
        gate = self.gate(torch.cat((own, context, tiers[..., None] / 3.,
                                   context.new_full((*tiers.shape, 1), noise_std)), -1)).sigmoid()
        result = (gate * self.output(context)).masked_fill(~valid.any(-1)[..., None], 0.)
        return result if extra is None else result + extra


class GroupedContext(nn.Module):
    def __init__(self, hidden, planned_layout=False, *, vector=False):
        super().__init__()
        self.slices = tuple(SPLIT128_LAYOUTS[PRIVATE_ONLY].values())
        self.groups = nn.ModuleList(AttributeMessages(end-start, hidden, planned_layout, vector=vector)
                                    for start, end in self.slices)

    def forward(self, states, tiers, graph, noise_std, *, valid=None, donor_tiers=None, planned_tiers=None):
        if donor_tiers is None:
            donor_tiers = gather(tiers, graph.ids)
        valid = graph.valid if valid is None else valid
        lower = None
        if self.groups[0].low_modulation is not None:
            # 只有本点刚收到增强段才使用这条路径。低档接收点仍可读取高档邻居。
            edges = valid & (tiers == len(states))[..., None] & (donor_tiers < len(states)) & (donor_tiers > 0)
            if edges.any():
                lower = edges
        layout = None if planned_tiers is None else (planned_tiers, gather(planned_tiers, graph.ids))
        return torch.cat([group([s[..., start:end] for s in states], tiers, donor_tiers, graph,
                                valid, noise_std, layout, lower=lower)
                          for (start, end), group in zip(self.slices, self.groups)], -1)


class AttributeContextLayer(nn.Module):
    def __init__(self, hidden=12, planned_sender=False, *, vector=False):
        super().__init__()
        self.sender = GroupedContext(hidden, planned_sender, vector=vector)
        self.receiver = GroupedContext(hidden, vector=vector)


def diagnostic_edge(q, ids, valid, focus, *, lower):
    """Pick one other-tier donor per recipient, preferring q1 below or the highest tier above."""
    donor = gather(q, ids)
    eligible = valid & (q == focus)[..., None] & ((donor < focus) if lower else (donor > focus))
    priority = donor if lower else -donor
    preferred = priority.masked_fill(~eligible, 10).amin(-1, keepdim=True)
    options = eligible & (priority == preferred)
    # Candidates already follow world distance. Break equal-tier matches by this order.
    return options & (options.long().cumsum(-1) == 1)


def _edges(q, graph, mode, focus):
    donor_q = gather(q, graph.ids)
    edge = None
    if mode != 'full':
        if focus not in (1, 2, 3) or mode not in ('low_off', 'low_base', 'high_base', 'high_all'):
            raise ValueError('invalid receiver context diagnostic')
        if mode == 'high_all':
            edge = graph.valid & (q == focus)[..., None] & (donor_q > focus)
        else:
            edge = diagnostic_edge(q, graph.ids, graph.valid, focus, lower=mode != 'high_base')
        # 只截断指向接收点的消息。保留共同前缀、实际档位以及邻居自身的全部译码。
        if mode in ('high_base', 'high_all'):
            donor_q = donor_q.masked_fill(edge, focus)
    return donor_q, edge


def spatial_increment(layer, completed, core, q, graph, sigma, *, mode='full', focus=None, prefix_trace=None):
    """前缀按到达顺序推进一次。只有本点或可见邻居收到新段时才加本层增量。"""
    level = len(completed) + 1
    donor_q, edge = _edges(q, graph, mode, focus)
    tiers, donors = q.clamp_max(level), donor_q.clamp_max(level)
    valid = graph.valid
    # low_base 在第 1 层保留该边，后续层直接继承这份状态，避免重复加回。
    if mode == 'low_off' or (mode == 'low_base' and level > 1):
        valid = valid & ~edge
    states = [*completed, core]
    delta = layer.receiver(states, tiers, graph, sigma, valid=valid, donor_tiers=donors)
    arrived = (tiers == level) | (valid & (donors == level)).any(-1)
    result = torch.where(arrived[..., None], core + delta, core)
    if prefix_trace is not None:
        prefix_trace.append((result, tiers, donors, graph, sigma))
    return result


def received_context(layers, states, q, graph, sigma, *, mode='full', focus=None, prefix_trace=None,
                     observations=None, parts=None, simulate=False):
    """One synchronous read per arrival. Replace the old correction only where a prefix arrived."""
    correction = torch.zeros_like(states[0])
    result = states[0]
    base_difference = None
    donor_q, edge = _edges(q, graph, mode, focus)
    # 末段覆盖全部保留点时，前面各层的外部修正一定被覆盖。只算末层，保留完整诊断回放路径。
    last = len(states)
    if (last > 1 and mode == 'full' and prefix_trace is None
            and isinstance(layers[last-1].receiver, TierMessages)
            and bool(((q == 0) | (q >= last) | (graph.valid & (donor_q >= last)).any(-1)).all())):
        return states[-1] + layers[last-1].receiver(
            states, q.clamp_max(last), graph, sigma, donor_tiers=donor_q.clamp_max(last), parts=parts)
    for level, layer in enumerate(layers[:len(states)], 1):
        receive = getattr(layer, 'predictor', layer.receiver) if simulate else layer.receiver
        tiers = q.clamp_max(level)
        donors = donor_q.clamp_max(level)
        valid = graph.valid
        if mode in ('low_off', 'low_base'):
            valid = valid & ~edge
        current_parts = [] if parts is not None else None
        current = receive(states[:level], tiers, graph, sigma, valid=valid, donor_tiers=donors,
                          **({'parts': current_parts} if parts is not None else {}))
        if mode == 'low_base':
            if level == 1:
                base_difference = receive(states[:1], tiers, graph, sigma) - current
            current = current + base_difference
        arrived = (q >= level) | (valid & (donors >= level)).any(-1)
        if parts is not None:
            # 混档中未收到任何新段的点沿用此前的分段贡献。
            parts.append(torch.zeros_like(current))
            parts[:] = [torch.where(arrived[..., None], new, old) for new, old in zip(current_parts, parts)]
        if hasattr(layer, 'cooperation'):
            # 做高档邻居消融时，选中边也必须从新增消息中消失。
            usable = valid & ~edge if mode in ('high_base', 'high_all') else valid
            visible = Neighborhood(graph.ids, usable, graph.position)
            result = layer.cooperation.decode(result, states[level-1] + current, tiers,
                                              visible, sigma, observations)
            correction = result - states[level-1]
        else:
            correction = torch.where(arrived[..., None], current, correction)
            result = states[level-1] + correction
        if prefix_trace is not None:
            # 只在接收端记录当层可见的结果。发送端模拟前缀时保持原路径。
            prefix_trace.append((result, tiers, donors, graph, sigma))
    return result
