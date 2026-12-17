"""Symbol-only experiment for levels 8–10 with known geometry section boundaries."""
import math
from contextvars import ContextVar

import numpy as np
import torch

from .center_jscc import Page
from .pair_frame import source_order
from .sibling_geometry import group_starts


def subcenters(grid, q):
    """Source positions in the same Morton order as the attribute path, before any framing."""
    ids, _, counts = source_order(q)
    unit = grid[ids].astype(np.float64)/65535.
    pieces = group_starts(counts)
    start = np.sort(np.concatenate(list(pieces.values())))
    if not len(start):
        raise ValueError('no retained groups')
    lengths = np.diff(np.r_[start, len(ids)])
    centers = np.add.reduceat(unit, start, axis=0) / lengths[:, None]
    quarter = np.arange(0, len(start), 32)
    n = np.minimum(32, len(start)-quarter)
    target = np.add.reduceat(centers, quarter, axis=0)/n[:, None]
    pages = np.minimum(128, len(start)-np.arange(0, len(start), 128))
    padded = np.pad(target, ((0, -len(n) % 4), (0, 0)))
    return (torch.tensor(padded.reshape(-1, 4, 3), dtype=torch.float32),
            torch.from_numpy(pages), torch.from_numpy(np.add.reduceat(lengths, quarter)))


class Section(Page):
    """Only public sizes, never a source value. Each page holds at most 128 group centers."""
    def __init__(self, sizes):
        super().__init__(sizes)
        self.rows = []
        levels, lengths, indices = [], [], []
        for level, keep in ((9, self.live[:, 1:2]), (8, self.live[:, 2:])):
            p, col = torch.where(keep)
            self.rows.append((p, col+(1 if level == 9 else 2)))
            for first in range(0, len(p), 32):
                lengths.append(min(32, len(p)-first))
                indices.extend([len(levels)] * lengths[-1])
                levels.append(level)
        self.levels = sizes.new_tensor(levels)
        self.lengths = self.mass.new_tensor(lengths)
        self.index = sizes.new_tensor(indices)
        self.coords = tuple(torch.cat(x) for x in zip(*self.rows))

    def scales(self, logs):
        out = self.mass.new_ones((*self.live.shape, 3))
        out[self.coords] = torch.exp2(logs[self.index])/65535.
        return out

    def normalize(self, centers):
        values = self.split(centers)
        peak = values.new_zeros(len(self.lengths), 3)
        peak.scatter_reduce_(0, self.index[:, None].expand(-1, 3), values[self.coords].abs(), 'amax')
        logs = torch.log2((peak*65535.).clamp_min(1.))
        normalized = values/self.scales(logs)
        normalized[:, 1:] = (normalized[:, 1:]+1.)*.5
        return normalized, logs


def transmit(net, ranges, page, centers, tables, snr):
    """Clean real I/Q pairs. No transmitted normalization scales outside the learned range field."""
    source, logs = page.normalize(centers)
    root, detail, extra = net.encode(page, centers, source, tables)
    with torch.no_grad():
        r = ranges.sender(logs, page.levels, page.lengths, 10. if snr is None else snr)
    return root, detail, r, extra


# 只在换档比较的收发模拟中设置。普通训练和独立验证沿用原噪声序列。
paired_slots = ContextVar('paired_slots', default=None)


def noise(x, seed, snr):
    if snr is None:
        return torch.zeros_like(x)
    align = paired_slots.get()
    if align is not None:
        return align(x, seed, snr)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    return torch.randn(x.shape, generator=generator, device=x.device) * math.sqrt(.5 * 10**(-snr/10.))


def pilot(template, seed, snr):
    # One common synchronization reference. It carries no source data.
    z = template.new_zeros(32, 2)
    z[:, 0] = 1.
    received = z + noise(z, seed+10, snr)
    return float((received-z).square().sum()/len(z))


@torch.no_grad()
def received_scales(ranges, page, y, power, again=None):
    # Two independent observations of identical neural symbols have half the noise power.
    physical = power
    if again is not None:
        y = (y+again)*.5
        power *= .5
    logs = ranges.receiver(y, page.levels, page.lengths, power, channel_power=physical)[0]
    return page.scales(logs)


def repeated_root_mask(page, joint):
    # Each real child contributes three uses per axis to the joint root copy.
    # For the repeat-only control each detail already consumes eight.
    n = page.valid.sum(1)
    length = 3*n if joint else 8+n
    return torch.arange(12, device=n.device)[None, :] < length[:, None]


def repeat_prefix(page, root, detail, k):
    """Copy exactly k times the number of subcenters per axis. Omit missing tail rows."""
    if k in (3, 6):
        return root[..., :2*k], detail[..., :2*k]
    if k != 9:
        raise ValueError('unknown prefix')
    used = repeated_root_mask(page, False)
    return root * used.repeat_interleave(2, 1)[:, None], detail


def pack(page, streams, mode, k, repeat_range):
    """Flat complex-baseband payload represented by adjacent real pairs."""
    root, detail, r, extra = streams
    fields = [root, detail, r]
    if repeat_range:
        fields.append(r)
    if mode == 'repeat':
        a, b = repeat_prefix(page, root, detail, k)
        if k == 9:
            used = repeated_root_mask(page, False)
            a = a.view(len(a), 3, 12, 2).transpose(1, 2)[used]
        fields.extend((a, b))
    elif mode == 'joint' and repeat_range and k in (6, 9):
        used = repeated_root_mask(page, True)
        fields.extend((root.reshape(-1, 3, 12, 2).transpose(1, 2)[used], extra[..., :12]))
        if k == 9:
            fields.append(extra[..., 12:])
    elif mode == 'absolute' and k in (3, 6, 9):
        fields.append(extra[..., :2*k])
    elif mode != 'base' or k:
        raise ValueError('invalid geometry mode')
    return tuple(x.reshape(-1, 2) for x in fields)


def send(page, streams, mode, k, repeat_range, seed, snr):
    """Each field has its own independent AWGN, paired between competing descriptions."""
    fields = pack(page, streams, mode, k, repeat_range)
    prefix = fields[:3]
    sections = [x + noise(x, seed+i, snr) for i, x in enumerate(prefix)]
    if repeat_range:
        sections.append(fields[3]+noise(fields[3], seed+3, snr))
    if mode == 'joint':
        # Keep the same direct observations as the absolute-only control.
        # The copied parent has independent noise. The small budget is the
        # literal prefix of the large one on both sides of the channel.
        sections.append(fields[4] + noise(fields[4], seed+5, snr))
        eps = noise(streams[3], seed+4, snr)
        sections.append(fields[5] + eps[..., :12].reshape(-1, 2))
        if k == 9:
            sections.append(fields[6] + eps[..., 12:].reshape(-1, 2))
    elif k:
        z = torch.cat(fields[3+int(repeat_range):])
        # Generate at the longest length before slicing for coupled prefix diagnostics.
        eps = noise(streams[3], seed+4, snr)[..., :2*k].reshape(-1, 2)
        if z.shape != eps.shape:
            raise ValueError('unequal redundancy budgets')
        sections.append(z+eps)
    return torch.cat(sections)


def unpack(page, y, mode, k, repeat_range, *, supplement=False):
    """Parse a complete message or an additional copy of its joint protection fields."""
    if supplement and mode != 'joint':
        raise ValueError('expected a joint protection field')
    if y.ndim != 2 or y.shape[1] != 2 or not torch.isfinite(y).all():
        raise ValueError('invalid geometry waveform')
    offset = 0

    def take(n, *shape):
        nonlocal offset
        offset += n
        if offset > len(y):
            raise ValueError('truncated geometry waveform')
        return y[offset-n:offset].reshape(*shape)

    nroot, nd = len(page.mass), len(page.index)
    nr, nc = len(page.lengths), nroot+nd
    root = detail = r = None
    if not supplement:
        root = take(nroot*36, nroot, 3, 24)
        detail = take(nd*24, nd, 3, 16)
        r = take(nr*15, nr, 30)
    again = take(nr*15, nr, 30) if repeat_range else None
    copies = extra = None

    def read_root_copy(joint):
        used = repeated_root_mask(page, joint)
        dup = y.new_zeros(nroot, 12, 3, 2)
        n = int(used.sum())
        dup[used] = take(n*3, n, 3, 2)
        return dup.transpose(1, 2).reshape(nroot, 3, 24)

    if mode == 'repeat' and k in (3, 6, 9):
        rr = read_root_copy(False) if k == 9 else take(nroot*3*k, nroot, 3, 2*k)
        width = min(k, 8)
        copies = (rr, take(nd*3*width, nd, 3, 2*width))
    elif mode == 'joint' and repeat_range and k in (6, 9):
        copies = (read_root_copy(True), None)
        extra = take(nc*18, nc, 3, 12)
        if k == 9:
            extra = torch.cat((extra, take(nc*9, nc, 3, 6)), dim=-1)
    elif mode == 'absolute' and k in (3, 6, 9):
        extra = take(nc*3*k, nc, 3, 2*k)
    elif mode != 'base' or k:
        raise ValueError('invalid receive mode')
    if offset != len(y):
        raise ValueError('unconsumed geometry symbols')
    return root, detail, r, again, copies, extra


def receive(net, ranges, page, tables, y, power, mode, k, repeat_range, *, training_branches=False):
    """Receiver needs only the public layout, negotiated mode, shared weights, pilot and samples."""
    root, detail, r, again, copies, extra = unpack(page, y, mode, k, repeat_range)
    scales = received_scales(ranges, page, r, power, again)
    primary = net.primary(page, (root, detail), scales, tables, power, copies)
    if extra is None:
        return primary[0]
    combined, direct = net.combine(primary, extra, tables[2], power)
    if training_branches:
        # Preserve the original auxiliary objective on the first description
        # alone, even when the fused prediction uses a repeated root.
        first = primary[0] if copies is None else net.primary(page, (root, detail), scales, tables, power)[0]
        return first, direct, combined
    return combined
