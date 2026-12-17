"""Combine learned descriptions using all received I/Q samples and a shared pilot."""
import math

import torch
from torch import nn

from .center_detail import decode_logs, lengths_for, normalize, unpack_details
from .center_jscc import IqCurve
from .center_link import noise
from .sibling_position_channel import RATES, band_rows


class RangeEvidence(nn.Module):
    """An independent third message. All three likelihoods share a global log-range grid."""
    def __init__(self):
        super().__init__()
        self.curve = IqCurve((5,), 512)

    def encode(self, logs, table):
        return self.curve.encode(logs/16., table)


def range_refs(ranges, scale, power):
    """Predict the first two waveforms using the receiver's estimate of complex noise power."""
    curve = ranges.receiver.curve
    snr = min(15., max(5., -10.*math.log10(power))) if power else 10.
    fine = scale.candidates(scale.curve.dictionary())
    grid = torch.linspace(0., 16., len(fine), device=fine.device)
    theta, _ = curve.interpolate(curve.phases(), grid)
    base = torch.stack((theta.cos(), theta.sin()), -1) * curve.amplitude(snr)[:, None]
    return grid, torch.cat((base.flatten(1), fine), 1)


def joint_mean(y, refs, grid, power, log_prior=None):
    # Each description has constant energy. Sum its AWGN log likelihood before marginalizing.
    if power <= 0.:
        raise ValueError('positive estimated noise power required')
    scores = (y @ refs.T)*(2./power)
    if log_prior is not None:
        scores = scores + log_prior
    return scores.softmax(-1) @ grid


@torch.no_grad()
def range_round(net, values, counts, db, seed):
    return range_wave(net, values, counts, db, seed)


def range_wave(net, values, counts, db, seed):
    """Send a third independent neural description for every scale in public tree order."""
    table = net.curve.dictionary()
    samples = []
    for j, value in enumerate(values):
        _, logs = normalize(value, lengths_for(counts, j, len(value)).to(table.device))
        z = net.encode(logs, table)
        samples.append((z+noise(z, seed+j, db)).reshape(-1, 2))
    return torch.cat(samples)


@torch.no_grad()
def repeated_ranges(ranges, values, counts, db, seed):
    # Repeat the original five symbols, without reusing their original AWGN.
    parts = []
    for j, value in enumerate(values):
        sizes = lengths_for(counts, j, len(value))
        _, logs = normalize(value, sizes)
        y = ranges.sender(logs, torch.full_like(sizes, j), sizes.float(), 10. if db is None else db)
        parts.append((y+noise(y, seed+j, db)).reshape(-1, 2))
    return torch.cat(parts)


def check_wave(wire, length):
    if wire.shape != (length, 2) or not torch.isfinite(wire).all():
        raise ValueError('wrong number of complex symbols or nonfinite I/Q sample')


@torch.no_grad()
def receive_scales(ranges, scale, wire, counts, power, extra, third=None, model=None, *, prior=None):
    """Jointly resolve distant alternatives, including candidates outside a local search window."""
    fields = list(unpack_details(wire, counts))
    n = sum(len(s)*3 for _, s, _, _ in fields)
    check_wave(extra, n*3)
    grid, refs = range_refs(ranges, scale, power)
    data = [torch.cat([r.view(-1, 10) for _, _, r, _ in fields]), extra.view(-1, 6)]
    if third is not None:
        check_wave(third, n*5)
        data.append(third.view(-1, 10))
        code = refs[:, :10] if model is None else model.encode(grid, model.curve.dictionary())
        refs = torch.cat((refs, code), dim=1)
    elif model is not None:
        raise ValueError('missing third range description')
    if power == 0.:
        return [decode_logs(ranges, j, sizes, r, power) for j, sizes, r, _ in fields]
    obs = torch.cat(data, dim=1)
    if prior is None:
        pred = torch.cat([joint_mean(part, refs, grid, power) for part in obs.split(512)])
    else:
        # Moments are fitted on separate training layouts, shared by both endpoints.
        mu, std = prior['mean'], prior['std']
        if (mu.shape != (8,3) or std.shape != mu.shape or not torch.isfinite(mu).all() or
                not torch.isfinite(std).all() or (std <= 0).any()):
            raise ValueError('invalid range prior')
        bias = -.5*((grid-mu[...,None])/std[...,None]).square()
        index = torch.cat([torch.arange(3, device=wire.device).repeat(len(s))+3*j
                           for j,s,_,_ in fields])
        bias = bias.flatten(0,1)
        pred = torch.cat([joint_mean(part, refs, grid, power, bias[idx])
                          for part,idx in zip(obs.split(512),index.split(512))])
    return list(pred.view(-1, 3).split([len(s) for _, s, _, _ in fields]))


class DetailEvidence(nn.Module):
    """Two independent neural descriptions of a normalized displacement at each level."""
    def __init__(self, rate, intervals):
        super().__init__()
        self.width = min(rate, 3)
        self.parts = nn.ModuleList(IqCurve((1, self.width-1), intervals) for _ in range(2))

    def encode(self, t, rounds, k):
        if rounds not in (1, 2) or k not in (1, self.width):
            raise ValueError('invalid number or width of displacement messages')
        return torch.cat([curve.encode(t, curve.dictionary())[..., :2*k]
                          for curve in self.parts[:rounds]], -1)


def detail_heads(net):
    return nn.ModuleList(DetailEvidence(rate, len(base.grid)-1)
                         for rate, base in zip(RATES[:8], net))


def modes():
    """Preinstalled per-level profiles, (widths, extra messages, repeat original chunk)."""
    full = tuple(min(3, r) for r in RATES[:8])
    return dict(small=((0,)*3+(1,)*5, 2, False),
                repeat=((0,)*3+full[3:], 2, True),
                complementary=((0,)*3+full[3:], 2, False),
                twice=((1,)*8, 1, False),
                triple=((1,)*8, 2, False),
                repeat_all=(full, 2, True),
                complementary_all=(full, 2, False))


def supplement_refs(curve, head, rounds, k, repeat):
    table = curve.dictionary()
    iq, values = curve.references(table)
    if repeat:
        if k != head.width:
            raise ValueError('a repeat must include one complete unit-power chunk')
        refs = iq[:, :2*k].repeat(1, rounds)
    else:
        t = torch.linspace(0., 1., len(values), device=iq.device)
        refs = head.encode(t, rounds, k)
    return torch.cat((iq, refs), 1), values


def detail_widths(heads, profile, repeat):
    if (heads is None or profile is None or len(heads) != 8 or len(profile) != 8 or
            any(k not in (0, 1, h.width) or (repeat and k == 1) for k,h in zip(profile, heads))):
        raise ValueError('invalid public displacement profile')
    return tuple(profile)


@torch.no_grad()
def detail_rounds(net, heads, values, counts, db, seed, profile, *, rounds=2, repeat=False):
    return detail_waves(net, heads, values, counts, db, seed, profile, rounds=rounds, repeat=repeat)


def detail_waves(net, heads, values, counts, db, seed, profile, *, rounds=2, repeat=False,
                 cooperation=None, vector_extra=None, relative_tail=None):
    """The profile is shared per level. No source-dependent indices or feedback are needed."""
    widths = detail_widths(heads, profile, repeat)
    if rounds not in (1, 2) or not any(widths):
        raise ValueError('empty or unsupported displacement messages')
    if vector_extra is not None and cooperation is not None:
        raise ValueError('两种位移编码不能叠加')
    if relative_tail is not None and (repeat or rounds != 2 or widths != (1,)*8):
        raise ValueError('实际位移编码要求每轴在第三轮发送一个复符号')
    if (cooperation is not None or vector_extra is not None) and (repeat or rounds != 2 or widths != (1,)*8):
        raise ValueError('grouped details require the three-round unit-width profile')
    parts = [[] for _ in range(rounds)]
    leaves = []
    for j, k in enumerate(widths):
        if not k:
            continue
        if vector_extra is not None and j < 3:
            # 使用原随机数张量的尺寸和种子。每个补充轮只取第一个 I/Q。
            for r in range(2):
                x = vector_extra[r][j]
                parts[r].append((j, torch.nn.functional.pad(x, (0, 2*heads[j].width-2)), k))
            continue
        curve, value = net[j], values[j]
        sizes = lengths_for(counts, j, len(value)).to(curve.grid.device)
        unit, logs = normalize(value, sizes)
        width = heads[j].width
        if repeat:
            obs = curve.encode(unit, curve.dictionary())[..., :2*width]
            parts_j = [obs]*rounds
        else:
            t = curve.to_uniform(unit, curve.knots())
            parts_j = heads[j].encode(t, rounds, width).split(2*width, -1)
        if cooperation is not None and j < 3:
            leaves.append((unit, logs, sizes, parts_j[1][..., :2]))
        for r, z in enumerate(parts_j):
            parts[r].append((j, z, k))
    if cooperation is not None:
        third = cooperation.transmit(leaves, counts, db)
    messages = []
    for r, entries in enumerate(parts):
        blocks = []
        for j, z, k in entries:
            # Common noise per physical I/Q slot for the repeat and the neural control.
            eps = noise(z, seed+8*r+j, db)
            sent = third[j] if cooperation is not None and j < 3 and r == 1 else z[..., :2*k]
            if relative_tail is not None and j >= 3 and r == 1:
                sent = relative_tail.transmit(j, values[j])
                if sent.shape != z[..., :2*k].shape:
                    raise ValueError('第三轮实际位移改变了符号数')
            blocks.append((sent + eps[..., :2*k]).reshape(-1, 2))
        messages.append(torch.cat(blocks))
    return tuple(messages)


def unpack_rounds(messages, counts, widths):
    rows = band_rows(counts)
    lengths = [3*n*k for k,n in zip(widths, rows)]
    if len(messages) not in (1, 2) or len(widths) != 8 or not sum(lengths):
        raise ValueError('invalid displacement messages')
    for x in messages:
        check_wave(x, sum(lengths))
    fields = zip(*(x.split(lengths) for x in messages))
    return [torch.cat([x.view(rows[j], 3, 2*widths[j]) for x in slot], -1)
            for j, slot in enumerate(fields)]


@torch.no_grad()
def recover(net, wire, counts, power, log_ranges, *, heads=None, messages=(),
            profile=None, repeat=False):
    """Decode all displacements against the receiver's log ranges."""
    result = []
    if messages:
        widths = detail_widths(heads, profile, repeat)
        received = unpack_rounds(messages, counts, widths)
    elif profile is not None or repeat:
        raise ValueError('missing displacement messages')
    for j, sizes, _, y in unpack_details(wire, counts):
        if log_ranges[j].shape != (len(sizes), 3) or not torch.isfinite(log_ranges[j]).all():
            raise ValueError('invalid received log ranges')
        scale = torch.repeat_interleave(log_ranges[j].exp2()/65535., sizes, dim=0)
        curve = net[j]
        table = curve.dictionary()
        if messages and widths[j] and power:
            refs = supplement_refs(curve, heads[j], len(messages), widths[j], repeat)
            y = torch.cat((y, received[j]), -1)
        else:
            refs = curve.references(table)
        value = torch.empty_like(scale)
        for start in range(0, len(y), 2048):
            sl = slice(start, start+2048)
            value[sl] = curve.estimate(y[sl], table, power, refs)
        result.append(((2*value-1.)*scale).numpy())
    return result
