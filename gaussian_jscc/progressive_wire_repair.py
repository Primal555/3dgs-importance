"""Prefix-causal repair of received Gaussian symbols before latent decoding."""
import torch
from torch import nn

from .pointnet_context import gather


class WireAttention(nn.Module):
    def __init__(self, prefix_width, segment_width, tier, hidden=64):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(2*prefix_width+tier+1, hidden), nn.SiLU())
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden)
        self.relative = nn.Linear(4, hidden, bias=False)
        self.readout = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, segment_width))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def tokens(self, prefix, available, scales, noise_std):
        values = prefix.masked_fill(~available, 0.)
        side = scales[:, None].expand(-1, prefix.shape[1], -1)
        noise = prefix.new_full((*prefix.shape[:-1], 1), noise_std)
        return self.input(torch.cat((values, available.to(prefix), side, noise), -1))

    def forward(self, prefix, available, scales, noise_std, geometry, *, donor_mask=None, skip_queries=None):
        ids, valid, relative = geometry
        own = self.tokens(prefix, available, scales, noise_std)
        donors = own if donor_mask is None else self.tokens(prefix, donor_mask, scales, noise_std)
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
    def __init__(self, prefix_width, segment_width, tier):
        super().__init__()
        final = nn.Linear(64, segment_width)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        self.own = nn.Sequential(nn.Linear(prefix_width+tier+1, 64), nn.SiLU(), final)
        self.context = WireAttention(prefix_width, segment_width, tier)
        self.start = prefix_width-segment_width
        self.end = prefix_width

    def forward(self, received, available, scales, sigma, geometry, donor_mask, skip, mode):
        prefix = received[..., :self.end]
        side = scales[:, None].expand(-1, prefix.shape[1], -1)
        noise = prefix.new_full((*prefix.shape[:-1], 1), sigma)
        delta = self.own(torch.cat((prefix, side, noise), -1))
        if mode == 'full':
            delta = delta + self.context(prefix, available, scales, sigma, geometry,
                                         donor_mask=donor_mask, skip_queries=skip)
        return prefix[..., self.start:] + sigma*delta


class ProgressiveWireRepair(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.layers = nn.ModuleList(SegmentRepair(hi, hi-lo, j)
                                    for j, (lo, hi) in enumerate(zip(widths, widths[1:]), 1))
        self.mode = 'full'

    def forward(self, codec, received, scales, q, xyz, sigma, target, details):
        if not sigma or self.mode == 'raw':
            return received
        geometry = None
        if self.mode == 'full':
            ids, valid, offsets = codec.neighbor.neighborhood(xyz, q > 0)
            own = torch.arange(q.shape[1], device=q.device)[None, :, None]
            geometry = ids, valid & (ids != own), offsets
        segments = []
        for tier, head in enumerate(self.layers[:scales.shape[1]], 1):
            available = codec.symbol_mask(q, head.end)
            active = q >= tier
            donor_mask = skip = None
            selected = codec.active_stage
            training_head = self.training and (tier in selected if isinstance(selected, tuple) else tier == selected)
            if training_head:
                censored = torch.rand(q.shape, device=q.device) < .2
                cap = torch.randint(tier, q.shape, device=q.device)
                donor_mask = codec.symbol_mask(torch.where(censored, q.minimum(cap), q), head.end)
                skip = torch.rand(q.shape, device=q.device) < .1
            log_scales = scales[:, :tier].log2()
            output = head(received, available, log_scales, sigma, geometry, donor_mask, skip, self.mode)
            segments.append(output.masked_fill(~active[..., None], 0))
            if training_head and target is not None:
                # Reuse the same observation and donor masks. The auxiliary gradient ends at the receiver.
                aux_output = (head(received.detach(), available, log_scales.detach(), sigma, geometry,
                                   donor_mask, skip, self.mode) if torch.is_grad_enabled() else output)
                clean = target[..., head.start:head.end].detach()
                loss = (aux_output[active]-clean[active]).square().mean()
                details.setdefault('wire_losses', {})[tier] = loss
                if not isinstance(selected, tuple):
                    details['wire_loss'] = loss
        return torch.cat(segments, -1)
