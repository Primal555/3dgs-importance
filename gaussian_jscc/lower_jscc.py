"""Continuous nonuniform displacement curves, one fixed-symbol neural channel per level."""
import torch
from torch import nn
from torch.nn import functional as F

from .center_detail import decode_logs, lengths_for, normalize, unpack_details
from .center_jscc import IqCurve
from .sibling_position_channel import RATES


class DisplacementCurve(IqCurve):
    """Train the source intervals, I/Q vectors and receiver prior together."""
    def __init__(self, rate, intervals):
        super().__init__((rate,) if rate <= 3 else (3, rate-3), intervals)
        self.width_logits = nn.Parameter(torch.zeros(intervals))
        self.log_prior = nn.Parameter(torch.zeros(4*intervals+1))

    def knots(self):
        widths = self.width_logits.softmax(0)
        return F.pad(widths.double().cumsum(0)[:-1].float(), (1, 1)) + self.grid.eq(1.).float()

    @torch.no_grad()
    def initialize(self, samples):
        # Smooth the training CDF with uniform mass so rare large offsets keep support.
        mass = torch.histc(samples, bins=4096, min=0., max=1.)
        mass = mass + mass.mean()
        cdf = mass.cumsum(0)/mass.sum()
        index = torch.searchsorted(cdf, self.grid[1:-1])
        knots = torch.cat((self.grid[:1], (index+.5)/len(mass), self.grid[-1:]))
        widths = knots.diff().clamp_min(.025/len(self.width_logits))
        self.width_logits.copy_(widths.log())
        normalized = self.to_uniform(samples, self.knots())
        counts = torch.bincount((normalized*(len(self.log_prior)-1)).round().long(),
                                minlength=len(self.log_prior))
        self.log_prior.copy_((counts+.1*counts.float().mean()).log())

    @staticmethod
    def to_uniform(x, knots):
        flat = x.reshape(-1).contiguous().clamp(0., 1.)
        i = torch.searchsorted(knots, flat, right=True).clamp(1, len(knots)-1)-1
        t = (flat-knots[i])/(knots[i+1]-knots[i])
        return ((i+t)/(len(knots)-1)).view_as(x)

    @staticmethod
    def from_uniform(x, knots):
        t = x.clamp(0., 1.)*(len(knots)-1)
        i = t.long().clamp_max(len(knots)-2)
        return torch.lerp(knots[i], knots[i+1], t-i)

    def encode(self, x, table):
        return super().encode(self.to_uniform(x, self.knots()), table)

    def references(self, table):
        t = torch.linspace(0., 1., len(self.log_prior), device=table.device)
        return super().encode(t, table), self.from_uniform(t, self.knots())

    def estimate(self, y, table, power, references=None, *, variance=False):
        flat = y.flatten(0, -2)
        if power == 0.:
            u = self.continuous(flat, table)
            mean = self.from_uniform(u, self.knots())
            var = torch.zeros_like(mean)
        else:
            iq, values = self.references(table) if references is None else references
            logits = (flat @ iq.T)*(2./power) + self.log_prior
            mass = logits.softmax(1)
            mean = mass @ values
            if variance:
                var = (mass * (values - mean[:, None]).square()).sum(1)
        if variance:
            return torch.stack((mean, var), -1).view(*y.shape[:-1], 2)
        return mean.view(y.shape[:-1])

    def decode(self, received, table, power, repeat=None):
        if repeat is not None:
            received = received + F.pad(repeat, (0, received.shape[-1]-repeat.shape[-1]))
        return self.estimate(received, table, power, variance=True)


def network():
    return nn.ModuleList(DisplacementCurve(k, n) for k, n in
                         zip(RATES[:8], (96, 128, 128, 192, 256, 384, 512, 512)))


@torch.no_grad()
def supplement(tx, values, counts, k, snr, seed):
    return supplement_wave(tx, values, counts, k, snr, seed)


def supplement_wave(tx, values, counts, k, snr, seed):
    table = tx.curve.dictionary()
    parts = []
    for j, value in enumerate(values):
        sizes = lengths_for(counts, j, len(value)).to(table.device)
        _, logs = normalize(value, sizes)
        parts.append(tx.send(logs, table, k, snr, seed+j))
    return torch.cat(parts)


@torch.no_grad()
def decode(net, ranges, wire, counts, power, *, precision=None, extra=None, k=0):
    if (precision is None) != (extra is None) or (precision is None) != (k == 0):
        raise ValueError('missing range refinement')
    if extra is not None and not torch.isfinite(extra).all():
        raise ValueError('invalid range refinement waveform')
    pos = 0
    if precision is not None:
        scale_refs = precision.candidates(precision.curve.dictionary())
    bands = []
    for j, sizes, r, y in unpack_details(wire, counts):
        logs = decode_logs(ranges, j, sizes, r, power)
        if precision is not None:
            stop = pos+logs.numel()*k
            logs = precision.receive(extra[pos:stop], logs, scale_refs, power, k)
            pos = stop
        scale = torch.repeat_interleave(logs.exp2()/65535., sizes, dim=0)
        curve = net[j]
        table = curve.dictionary()
        offset_refs = curve.references(table)
        recovered = torch.empty_like(scale)
        for start in range(0, len(y), 2048):
            sl = slice(start, start+2048)
            recovered[sl] = curve.estimate(y[sl], table, power, offset_refs)
        bands.append(((2*recovered-1.)*scale).numpy())
    if extra is not None and pos != len(extra):
        raise ValueError('unconsumed refinement symbols')
    return bands
