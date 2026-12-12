"""Receiver-only checks for the joint neural center descriptions."""
from dataclasses import dataclass

import torch
from torch import nn

from .center_link import noise, pack, repeated_root_mask, unpack


def third_round(page, streams, length, seed, snr):
    """Repeat the entire second round. Keep an independent AWGN stream for each field."""
    fields = pack(page, streams, 'joint', length, True)
    observed = [fields[i]+noise(fields[i], seed+i+3, snr) for i in (3, 4)]
    eps = noise(streams[3], seed+8, snr)
    observed.append(fields[5]+eps[..., :12].reshape(-1, 2))
    if length == 9:
        observed.append(fields[6]+eps[..., 12:].reshape(-1, 2))
    return torch.cat(observed)


@dataclass
class Evidence:
    tree: torch.Tensor
    direct: torch.Tensor
    old: torch.Tensor
    features: torch.Tensor | None

    def fuse(self, model=None):
        if self.features is None:
            return self.tree, self.old
        logits = self.old if model is None else self.old + model(self.features)
        return torch.lerp(self.tree, self.direct, logits.sigmoid()), logits


class Reliability(nn.Module):
    """One residual logit shared across all axes, SNRs, lengths and round counts."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(28, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(),
                                    nn.Linear(48, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def tree_checks(net, page, tables, scales, roots, detail, a, b, power):
    """Compare whole-page hypotheses and changing only the disputed child.

    The decoder reconstructs relative offsets using the received ranges. Re-fitting
    a fresh range to a hypothesis would mask disagreement with the received scale.
    """
    x = a.new_zeros((*page.valid.shape, 3))
    y = torch.zeros_like(x)
    x[page.valid], y[page.valid] = a, b
    hypotheses = [page.split(x), page.split(y)]
    for j in range(4):
        replacement = x.clone()
        replacement[:, j] = y[:, j]
        hypotheses.append(page.split(replacement))
    nodes = torch.stack(hypotheses)
    parent = net.root.encode(nodes[:, :, 0], tables[0])
    mask = repeated_root_mask(page, True).repeat_interleave(2, -1)[:, None]
    mismatch = (parent-roots[0]).square().sum(-1)
    for obs in roots[1:]:
        mismatch += ((parent-obs).square()*mask).sum(-1)
    count = 12 + (len(roots)-1)*mask.sum(-1)/2
    parent_cost = torch.log1p(mismatch/(power*count))
    norm = nodes[:, :, 1:] / scales[:, 1:]
    live = page.live[:, 1:]
    estimated = net.delta.encode((norm[:, live]+1)*.5, tables[1])
    delta_cost = torch.zeros_like(norm)
    delta_cost[:, live] = torch.log1p((estimated-detail).square().sum(-1)/(8*power))
    outside = torch.log1p((norm.abs()-1).clamp_min(0))
    p, c = torch.where(page.valid)
    checks = []
    for h in (0, 1, 2+c):
        checks.extend((parent_cost[h, p], delta_cost[h, p, 0], delta_cost[h, p, 1+c//2],
                       outside[h, p, 0], outside[h, p, 1+c//2]))
    return checks


@torch.no_grad()
def evidence(net, ranges, page, tables, wave, power, length, third=None):
    return differentiable_evidence(net, ranges, page, tables, wave, power, length, third)


def differentiable_evidence(net, ranges, page, tables, wave, power, length, third=None):
    """Use only received samples, protocol sizes, the pilot and preinstalled networks."""
    root, detail, r, again, copies, extra = unpack(page, wave, 'joint', length, True)
    roots, direct = [root, copies[0]], [extra]
    observations = [r, again]
    if third is not None:
        _, _, _, last, more, other = unpack(page, third, 'joint', length, True, supplement=True)
        observations.append(last)
        roots.append(more[0])
        direct.append(other)
    # Equal gain combining of identical neural waveforms under independent AWGN.
    # The tree decoder sums log likelihoods only on the actually copied prefix.
    estimates = ranges.receiver(sum(observations)/len(observations), page.levels,
                                page.lengths, power/len(observations), channel_power=power)[0]
    scales = page.scales(estimates)
    primary = net.primary(page, (root, detail), scales, tables, power, (sum(roots[1:]), None))
    absolute = net.absolute.decode(sum(direct)/len(direct), tables[2], power/len(direct)).unbind(-1)
    a, va = primary
    b, vb = absolute
    if power == 0.:
        return Evidence(a, b, torch.zeros_like(a), None)
    old = net.fusion_logits(primary, absolute, power, length)
    gap = (a-b).abs()
    features = [a, b, (va+1.e-12).log()/10., (vb+1.e-12).log()/10.,
                (gap+1.e-7).log()/10., old/5., gap.new_full(gap.shape, power),
                gap.new_full(gap.shape, length/9.), gap.new_full(gap.shape, float(third is not None))]
    # Compare each re-encoded absolute candidate with each observation individually.
    for candidate in (a, b):
        encoded = net.absolute.encode(candidate, tables[2])[..., :2*length]
        residuals = [torch.log1p((obs-encoded).square().sum(-1)/(length*power)) for obs in direct]
        features.extend(((residuals[0]+residuals[-1])*.5, (residuals[0]-residuals[-1]).abs()))
    features.extend(tree_checks(net, page, tables, scales, roots, detail, a, b, power))
    return Evidence(a, b, old, torch.stack(features, -1))
