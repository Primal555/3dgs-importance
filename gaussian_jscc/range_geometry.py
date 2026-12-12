"""Differentiable range path. Minibatches contain whole 32-page runs of the real tree."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from . import pair_analog as analog
from .pair_burst import repeat_level
from .range_jscc import START, STOP, SYMBOLS, WIDTH
from .sibling_control import SYNC
from .sibling_geometry import join_centers
from .sibling_position_channel import ROOT_PAGE, RATES, analyze, tree_sizes, complex_noise


def tensor(a, device):
    return torch.as_tensor(a, device=device, dtype=torch.float32)


class Layout:
    """A full frame split at range boundaries. The final window can be short."""
    def __init__(self, unit, counts, bounds, profile):
        self.counts = np.asarray(counts, np.int64)
        self.bounds = bounds
        self.unit = unit
        self.groups, self.pages = tree_sizes(self.counts)
        self.bands = analyze(unit, self.counts)
        self.profile = profile
        self.logs, self.lengths, self.indices, self.frequencies = [], [], [], []
        for j, v in enumerate(self.bands):
            if j < STOP:
                lengths = analog.range_runs(self.counts, j, len(v))
                starts = np.cumsum(lengths) - lengths
                peaks = np.maximum.reduceat(abs(v), starts, axis=0) if len(v) else np.empty((0, 3))
                self.logs.append(np.log2(np.maximum(1., peaks * 65535)))
                self.lengths.append(lengths)
                self.indices.append(np.repeat(np.arange(len(lengths)), lengths))
            if j < START:
                self.frequencies.append((profile.local.alpha[j], analog._frequencies(RATES[j], profile.local.ratios[j])))
            else:
                self.frequencies.append((profile.alpha[j-START], analog._tones(RATES[j], profile.ratios[j-START])))
        self.windows = math.ceil(len(self.pages) / 32)
        self.points = np.r_[0, np.cumsum(self.groups)]
        self.low_offsets = [np.r_[0, np.cumsum(self.groups // (2 << j))] for j in range(START)]

    def observe(self, snr, seed, device, window=None, *, baseline=False):
        """One independent draw for every active field. No phase decoder is in the learned path."""
        first = 0 if window is None else window * 32
        stop = len(self.pages) if window is None else min(first + 32, len(self.pages))
        if first >= stop:
            raise ValueError('empty page window')
        lo, hi = first * ROOT_PAGE, min(stop * ROOT_PAGE, len(self.groups))
        group_sizes = self.groups[lo:hi]
        rows = slice(self.points[lo], self.points[hi])
        w = analog.send_world(self.bounds, seed+29873, snr)
        box = analog.read_world(w)
        pilot = float(np.mean(abs(analog.observed(SYNC, seed+7, snr)-SYNC)**2, dtype=np.float64))
        repeat = repeat_level({5.: 16, 7.5: 8}.get(snr, 4))
        low, observations = [], []
        logs, levels, lengths, noise, reference, sensitivity = [], [], [], [], [], []
        group_no = np.arange(hi-lo)
        borders = self.points[lo:hi+1] - self.points[lo]
        for j, band in enumerate(self.bands):
            base = seed + 19 + 12907*j
            if j < START:
                a, b = self.low_offsets[j][[lo, hi]]
            else:
                size = ROOT_PAGE >> (j-START+1) if j < STOP else 1
                a, b = first * size, min(stop * size, len(band))
            v = band[a:b]
            if j < STOP:
                index = self.indices[j][a:b]
                # A low band may share its range with the preceding/following page.
                if len(index):
                    k, end = index[0], index[-1]+1
                    index = index-k
                else:
                    k = end = 0
                source = self.logs[j][k:end]
                bound = np.exp2(source[index]) / 65535.
                if j < START or baseline:
                    phase = analog.phase(source/8.-1., analog.RANGE_FREQ)
                    obs = analog.observed(phase, base+673, snr)
                    decoded = (1 + analog._fit_phase(obs, analog.RANGE_FREQ))*8
                if j < START:
                    low_bound = np.exp2(decoded[index])/65535.
                else:
                    if self.lengths[j][k:end].sum() != b-a:
                        raise ValueError('minibatch split a protected range group')
                    logs.append(source)
                    levels.append(np.full(len(source), j))
                    lengths.append(self.lengths[j][k:end])
                    if baseline:
                        reference.append(decoded)
                    eps = (np.zeros((len(source), 3, 5), np.complex64) if snr is None else
                           complex_noise((len(source), 3, 5), base+673, snr))
                    noise.append(eps.view(np.float32).reshape(len(source), WIDTH))
            else:
                bound = 1.
            alpha, freq = self.frequencies[j]
            clean = analog._encode(v/bound, alpha, freq)
            wire = analog.observed(clean, base, snr)
            if j == repeat:
                wire[..., 0] += analog.observed(clean[..., 0], base+1763, snr)
            if j < START:
                low.append(analog._decode(wire, alpha, freq)*low_bound*.5)
                continue
            values = analog.decode_center_phases(wire, alpha, freq)
            if j == STOP:
                roots = (values+1.)*.5
                break
            step = 1 << (j - START)
            # Active sibling pairs are contiguous, including a possible uneven final pair.
            left = np.arange(len(v)) * (2*step)
            right = left + step
            limit = np.minimum(right + step, len(group_sizes))
            weight = (limit-right)/(limit-left)
            g = group_no // (2*step)
            signed = np.zeros(len(g))
            valid = g < len(v)
            signed[valid] = weight[g[valid]] - (group_no[valid] % (2*step) >= step)
            observations.append((tensor(values, device), torch.as_tensor(index, device=device),
                                 torch.as_tensor(g, device=device), tensor(signed[:, None], device)))
            if baseline:
                # Sensitivity for reporting only. Never provided to either neural network.
                factor = (borders[right]-borders[left])*weight**2 + (borders[limit]-borders[right])*(1-weight)**2
                energy = factor[:, None] * (v*self.bounds[3:])**2
                starts = np.cumsum(self.lengths[j][k:end])-self.lengths[j][k:end]
                sensitivity.append(np.add.reduceat(energy, starts, axis=0) if len(v) else energy)
        local = join_centers(np.zeros((len(group_sizes), 3)), low, group_sizes, 8)
        target = self.unit[rows]*self.bounds[3:]+self.bounds[:3]
        data = RangeSample()
        data.device = device
        data.snr, data.seed, data.pilot = snr, seed, pilot
        data.box, data.roots = tensor(box, device), tensor(np.repeat(roots, self.pages[first:stop], axis=0), device)
        data.local = tensor(local, device)
        data.point_groups = torch.as_tensor(np.repeat(group_no, group_sizes), device=device)
        data.target = tensor(target, device)
        data.diagonal = max(1e-8, float(np.linalg.norm(self.bounds[3:])))
        data.observations = observations
        data.logs = tensor(np.concatenate(logs), device)
        data.levels = torch.as_tensor(np.concatenate(levels), device=device, dtype=torch.long)
        data.lengths = tensor(np.concatenate(lengths), device)
        data.noise = tensor(np.concatenate(noise), device)
        if baseline:
            data.reference = tensor(np.concatenate(reference), device)
            data.sensitivity = tensor(np.concatenate(sensitivity), device)
        return data


class RangeSample:
    def xyz(self, decoded):
        centers = self.roots
        offset = 0
        for values, index, group, signed in self.observations:
            if len(values) == 0:
                continue
            scales = torch.exp2(decoded.index_select(0, index + offset)) / 65535.
            deltas = torch.nn.functional.pad(values * scales, (0, 0, 0, 1))
            centers = centers + deltas.index_select(0, group) * signed
            offset += (len(values)+31)//32
        if offset != len(decoded):
            raise ValueError('range reconstruction did not consume every triplet')
        unit = centers.index_select(0, self.point_groups) + self.local
        return unit * self.box[3:] + self.box[:3]

    def forward(self, net, *, repair=True, auxiliary=True):
        cond = 10. if self.snr is None else self.snr
        z = net.sender(self.logs, self.levels, self.lengths, cond)
        y = z + self.noise
        pred, restored, c = net.receiver(y, self.levels, self.lengths, self.pilot, repair=repair)
        losses = {}
        err = ((self.xyz(pred) - self.target)/self.diagonal).square().sum(1)
        losses['point'] = err.mean()
        losses['tail'] = err.topk(max(1, math.ceil(.01*len(err)))).values.mean()
        l1 = torch.nn.functional.smooth_l1_loss(pred/8, self.logs/8, reduction='none').mean(1)
        losses['range'] = torch.stack([l1[self.levels == j].mean() for j in range(START, STOP)
                                      if (self.levels == j).any()]).mean()
        if auxiliary and repair and self.snr is not None:
            losses['wire'] = net.receiver.auxiliary(y, c, z, self.pilot, 10**(-self.snr/10))
        return losses, pred, z, restored

    @torch.no_grad()
    def metrics(self, pred):
        distance = (self.xyz(pred)-self.target).norm(dim=1)
        ratios = (torch.exp2(pred-self.logs)-1).abs()
        axis = self.sensitivity.argmax(1, keepdim=True)
        return dict(world_rmse=distance.square().mean().sqrt().item(),
                    world_p99=distance.kthvalue(math.ceil(.99*len(distance))).values.item(),
                    relative_rms=ratios.square().mean().sqrt().item(),
                    worst_axis_rms=ratios.gather(1, axis).square().mean().sqrt().item(),
                    layers={str(i): ratios[self.levels==i].square().mean().sqrt().item()
                            for i in range(START, STOP) if (self.levels==i).any()})

    @torch.no_grad()
    def compare(self, model):
        _, pred, z, fixed = self.forward(model, auxiliary=False)
        y = z + self.noise
        direct, _, _ = model.receiver(y, self.levels, self.lengths, self.pilot, repair=False)
        mse = lambda x: float((x-z).square().sum(1).mean()/SYMBOLS)
        return dict(P=self.metrics(self.reference), N=self.metrics(pred), raw=self.metrics(direct),
                    wire_mse=mse(fixed), raw_wire_mse=mse(y), pilot=self.pilot,
                    tx_power=float(z.square().sum(1).mean()/SYMBOLS),
                    saturation=float(((pred < .01) | (pred > 15.99)).float().mean()))
