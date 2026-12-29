"""Prefix-causal repair of received Gaussian symbols before latent decoding."""
import torch
from torch import nn
from torch.nn import functional as F

from .pointnet_context import gather


class WireAttention(nn.Module):
    def __init__(self, prefix_width, segment_width, tier, hidden=64, *, correction_width=0):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(2*prefix_width+tier+1, hidden), nn.SiLU())
        self.correction = nn.Parameter(torch.zeros(hidden, correction_width)) if correction_width else None
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden)
        self.relative = nn.Linear(4, hidden, bias=False)
        self.readout = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, segment_width))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def tokens(self, prefix, available, scales, noise_std, correction=None):
        values = prefix.masked_fill(~available, 0.)
        side = scales[:, None].expand(-1, prefix.shape[1], -1)
        noise = prefix.new_full((*prefix.shape[:-1], 1), noise_std)
        inputs = torch.cat((values, available.to(prefix), side, noise), -1)
        if correction is None:
            return self.input(inputs)
        # 训练中邻居可能被临时降档，修正量也必须服从这条边的前缀限制。
        visible = correction.masked_fill(~available[..., :correction.shape[-1]], 0.)
        return self.input[1](self.input[0](inputs) + F.linear(visible, self.correction))

    def forward(self, prefix, available, scales, noise_std, geometry, *, donor_mask=None, skip_queries=None,
                correction=None):
        ids, valid, relative = geometry
        own = self.tokens(prefix, available, scales, noise_std, correction)
        donors = own if donor_mask is None else self.tokens(prefix, donor_mask, scales, noise_std, correction)
        if donor_mask is not None:
            valid = valid & gather(donor_mask.any(-1), ids)
        if skip_queries is not None:
            valid = valid & ~skip_queries[..., None]
        offset = self.relative(relative)
        keys = gather(self.key(donors), ids) + offset
        logits = (self.query(own)[:, :, None]*keys).sum(-1) / (own.shape[-1]**.5)
        weights = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(-1) * valid
        values = gather(self.value(donors), ids) + offset
        context = (values*weights[..., None]).sum(2)
        correction = self.readout(context)
        return correction.masked_fill(~valid.any(-1)[..., None], 0.)


class SegmentRepair(nn.Module):
    def __init__(self, prefix_width, segment_width, tier, *, repaired_prefix=False):
        super().__init__()
        final = nn.Linear(64, segment_width)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        self.own = nn.Sequential(nn.Linear(prefix_width+tier+1, 64), nn.SiLU(), final)
        self.start = prefix_width-segment_width
        self.end = prefix_width
        width = self.start if repaired_prefix else 0
        # 保留原始观测。附加有符号的修正量，二者之和即已修复的前缀。
        # 零初始化不消耗随机数，保证原有各层的初值与基线一致。
        self.correction = nn.Parameter(torch.zeros(64, width)) if width else None
        self.context = WireAttention(prefix_width, segment_width, tier, correction_width=width)

    def forward(self, received, available, scales, sigma, geometry, donor_mask, skip, mode, correction=None,
                *, return_parts=False):
        prefix = received[..., :self.end]
        side = scales[:, None].expand(-1, prefix.shape[1], -1)
        noise = prefix.new_full((*prefix.shape[:-1], 1), sigma)
        inputs = torch.cat((prefix, side, noise), -1)
        if correction is None:
            delta = self.own(inputs)
        else:
            hidden = self.own[0](inputs) + F.linear(correction, self.correction)
            delta = self.own[2](self.own[1](hidden))
        peer = None
        if mode == 'full':
            peer = self.context(prefix, available, scales, sigma, geometry,
                                donor_mask=donor_mask, skip_queries=skip, correction=correction)
        restored = prefix[..., self.start:] + sigma*(delta if peer is None else delta+peer)
        if return_parts:
            # 与码字监督共用本次的邻域掩码。两路修正量仍在归一化后的 I/Q 空间中。
            return restored, (sigma*delta, torch.zeros_like(delta) if peer is None else sigma*peer)
        return restored


class ProgressiveWireRepair(nn.Module):
    def __init__(self, widths, *, repaired_prefix=False):
        super().__init__()
        self.layers = nn.ModuleList(SegmentRepair(hi, hi-lo, j, repaired_prefix=repaired_prefix)
                                    for j, (lo, hi) in enumerate(zip(widths, widths[1:]), 1))
        self.mode = 'full'
        self.repaired_prefix = repaired_prefix
        self.disabled_tiers = ()

    @staticmethod
    def training_masks(codec, q, tier, width):
        censored = torch.rand(q.shape, device=q.device) < .2
        cap = torch.randint(tier, q.shape, device=q.device)
        donor = codec.symbol_mask(torch.where(censored, q.minimum(cap), q), width)
        skip = torch.rand(q.shape, device=q.device) < .1
        return donor, skip

    def forward(self, codec, received, scales, q, xyz, sigma, target, details, *, increments=None, graph=None):
        if self.training and self.disabled_tiers:
            raise ValueError('仅允许在评估时关闭指定段的码字修复')
        if not sigma or self.mode == 'raw':
            return received
        geometry = None
        if self.mode == 'full' and graph is not None:
            geometry = graph.ids, graph.valid, graph.position[..., :4]
        elif self.mode == 'full':
            ids, valid, offsets = codec.neighbor.neighborhood(xyz, q > 0)
            own = torch.arange(q.shape[1], device=q.device)[None, :, None]
            geometry = ids, valid & (ids != own), offsets
        segments = []
        for tier, head in enumerate(self.layers[:scales.shape[1]], 1):
            available = codec.symbol_mask(q, head.end)
            active = q >= tier
            split = increments is not None and tier > 1
            if tier in self.disabled_tiers:
                segments.append(received[..., head.start:head.end].masked_fill(~active[..., None], 0.))
                if split:
                    zero = torch.zeros_like(segments[-1])
                    increments.append((zero, zero))
                continue
            donor_mask = skip = None
            selected = codec.active_stage
            training_head = self.training and (tier in selected if isinstance(selected, tuple) else tier == selected)
            if training_head:
                if details is not None and 'tier_masks' in details:
                    donor_mask, skip = details['tier_masks'].pop(tier)
                elif details is not None and 'replay_masks' in details:
                    donor_mask, skip = details.pop('replay_masks')
                else:
                    donor_mask, skip = self.training_masks(codec, q, tier, head.end)
            log_scales = scales[:, :tier].log2()
            correction = None
            if self.repaired_prefix and head.start:
                correction = (torch.cat(segments, -1)-received[..., :head.start]).masked_fill(
                    ~available[..., :head.start], 0.)
            output = head(received, available, log_scales, sigma, geometry, donor_mask, skip, self.mode,
                          correction, return_parts=split)
            if split:
                output, parts = output
                increments.append(tuple(part.masked_fill(~active[..., None], 0.) for part in parts))
            segments.append(output.masked_fill(~active[..., None], 0))
            if training_head and target is not None:
                # Reuse the same observation and donor masks. The auxiliary gradient ends at the receiver.
                aux_output = (head(received.detach(), available, log_scales.detach(), sigma, geometry,
                                   donor_mask, skip, self.mode, None if correction is None else correction.detach())
                              if torch.is_grad_enabled() else output)
                clean = target[..., head.start:head.end].detach()
                if details.get('paired_prefix'):
                    # 仅完整副本参与码字监督，短前缀只根据语义和属性恢复学习。
                    if tier != 1 or len(aux_output) != 2*len(clean):
                        raise ValueError('q1 成对前缀与码字目标长度不匹配')
                    aux_output = aux_output[:len(clean)]
                    active = active[:len(clean)]
                chunks = details.get('render_chunks')
                if chunks and tier > 1:
                    # 原批内按当前档点取均值，整场再按保留点数加权。混档时两者不同。
                    per_block = (aux_output-clean).square().mean(-1).masked_fill(~active, 0).sum(1)
                    totals = torch.stack((per_block, active.sum(1), (q > 0).sum(1)), -1)
                    error, donors, kept = torch.stack([b.sum(0) for b in totals.split(chunks)]).unbind(1)
                    loss = (error / donors.clamp_min(1) * kept).sum() / kept.sum()
                else:
                    loss = (aux_output[active]-clean[active]).square().mean()
                details.setdefault('wire_losses', {})[tier] = loss
                if not isinstance(selected, tuple):
                    details['wire_loss'] = loss
        return torch.cat(segments, -1)
