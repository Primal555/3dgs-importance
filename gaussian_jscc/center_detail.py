"""Neural JSCC for the eight position-detail levels below recovered centers."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .center_jscc import IqCurve
from .center_link import noise
from .pair_frame import source_order
from .range_experiment import TRAIN, scene_data, tier_vector, write
from .sibling_geometry import join_centers
from .sibling_position_channel import RATES, analyze, band_rows, tree_sizes


def detail_network():
    return nn.ModuleList([IqCurve((k,) if k <= 3 else (3,k-3), 64 if k <= 3 else 128)
                          for k in RATES[:8]])


def lengths_for(counts, level, n):
    if level < 3:
        sizes = np.asarray(counts) // (2 << level)
        sizes = sizes[sizes > 0]
    else:
        sizes = np.minimum(32, n-np.arange(0,n,32))
    if sizes.sum() != n:
        raise ValueError('range groups do not cover detail level')
    return torch.tensor(sizes, dtype=torch.long)


def normalize(values, sizes):
    value = torch.as_tensor(values, dtype=torch.float32, device=sizes.device)
    index = torch.repeat_interleave(torch.arange(len(sizes), device=sizes.device), sizes,
                                    output_size=len(value))
    peak = value.new_zeros((len(sizes),3))
    peak.scatter_reduce_(0, index[:,None].expand(-1,3), value.abs(), 'amax')
    logs = torch.log2((peak*65535.).clamp_min(1.))
    unit = .5 + .5*value/(torch.exp2(logs[index])/65535.)
    return unit, logs


def reconstruct(centers, details, counts):
    """Invert five intra-region levels and three point levels, including unpaired tails."""
    groups, pages = tree_sizes(counts)
    if len(details) != 8 or not len(pages):
        raise ValueError('expected eight lower detail levels and nonempty geometry')
    quarter = np.minimum(32, len(groups)-np.arange(0,len(groups),32))
    offsets = [np.asarray(x, dtype=np.float64)*.5 for x in details]
    roots = join_centers(centers, offsets[3:], quarter, 32)
    return join_centers(roots, offsets[:3], groups, 8)


@torch.no_grad()
def transmit_details(net, ranges, values, counts, snr, seed, *, sender_snr=None):
    return detail_wave(net, ranges, values, counts, snr, seed, sender_snr=sender_snr)


def detail_wave(net, ranges, values, counts, snr, seed, *, sender_snr=None, vector_first=None):
    # Cached clean signals still use the transmitter's operating SNR.
    condition = snr if sender_snr is None else sender_snr
    fields = []
    for j, v in enumerate(values):
        sizes = lengths_for(counts, j, len(v)).to(net[j].grid.device)
        unit, logs = normalize(v, sizes)
        levels = torch.full_like(sizes, j)
        r = ranges.sender(logs, levels, sizes.float(), 10. if condition is None else condition)
        curve = net[j]
        z = vector_first[j] if vector_first is not None and j < 3 else curve.encode(unit, curve.dictionary())
        fields.extend((r+noise(r, seed+2*j, snr), z+noise(z, seed+2*j+1, snr)))
    return torch.cat([f.reshape(-1,2) for f in fields])


def unpack_details(wire, counts):
    offset = 0
    if wire.ndim != 2 or wire.shape[1] != 2 or not torch.isfinite(wire).all():
        raise ValueError('invalid detail waveform')
    for j, n in enumerate(band_rows(counts)[:8]):
        sizes = lengths_for(counts, j, n).to(wire.device)
        stop = offset + 15*len(sizes)
        end = stop + 3*n*RATES[j]
        if end > len(wire):
            raise ValueError('short detail waveform')
        r = wire[offset:stop].reshape(-1,30)
        z = wire[stop:end].reshape(n,3,2*RATES[j])
        offset = end
        yield j, sizes, r, z
    if offset != len(wire):
        raise ValueError('unconsumed detail symbols')


def decode_logs(ranges, j, sizes, r, power):
    if j < 3:
        # The trained range repair has no embedding for leaf levels.
        return ranges.receiver.inverse(r, power)
    return ranges.receiver(r, torch.full_like(sizes,j), sizes.float(), power)[0]


@torch.no_grad()
def receive_details(net, ranges, wire, counts, power):
    details = []
    for j, sizes, r, z in unpack_details(wire, counts):
        n = len(z)
        logs = decode_logs(ranges, j, sizes, r, power)
        scale = torch.repeat_interleave(logs.exp2()/65535., sizes, dim=0)
        curve = net[j]
        table = curve.dictionary()
        recovered = torch.empty((n,3))
        for a in range(0,n,4096):
            part = z[a:a+4096]
            recovered[a:a+4096] = curve.decode(part, table, power)[...,0]
        details.append(((2*recovered-1.)*scale).numpy())
    return details


def train(root, out, seed=42, updates=800):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = detail_network()
    data, hashes = {}, {}
    for i, scene in enumerate(TRAIN):
        raw, _, geom, grid, order = scene_data(root, scene)
        del raw
        q = tier_vector(root, grid, geom, order, 3, seed+100*i+3)
        hashes[scene] = hashlib.sha256(q.tobytes()).hexdigest()
        ids, _, counts = source_order(q)
        bands = analyze(grid[ids]/65535., counts)
        for j, v in enumerate(bands[:8]):
            normalized, _ = normalize(v, lengths_for(counts,j,len(v)))
            data[i,j] = normalized.flatten()
    write(out/'plan.json', dict(layouts=hashes, rates=RATES[:8], updates_per_level=updates,
          seed=seed, objective='normalized displacement MSE', snr=[5,15], batch=512,
          code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    stats = []
    for j, curve in enumerate(model):
        opt = torch.optim.AdamW(curve.parameters(),lr=.003,weight_decay=0.)
        losses = []
        for step in range(updates):
            src = data[step%len(TRAIN),j]
            target = src[torch.randint(len(src),(512,))]
            db = 5.+10.*torch.rand(()).item()
            power = 10**(-db/10.)
            table = curve.dictionary()
            clean = curve.encode(target, table)
            obs = clean + torch.randn_like(clean)*(power*.5)**.5
            pred = curve.decode(obs, table, power)[...,0]
            loss = (pred-target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(curve.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        stats.append(dict(level=j, first_100=np.mean(losses[:100]), last_100=np.mean(losses[-100:])))
        print(stats[-1], flush=True)
    torch.save(model.state_dict(), out/'final.pt')
    write(out/'complete.json', stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.root, args.out)
