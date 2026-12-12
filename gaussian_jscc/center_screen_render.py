"""Paired Truck renders, fixed tier order and block sizes. Decode attributes afresh for each XYZ."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from .center_detail import detail_network, receive_details, reconstruct, transmit_details
from .center_full_link import (attribute_observations, gain_decode, gain_signal, received_scene,
                               world_decode, world_signal)
from .center_full_render import digest, renderer, score, truck
from .center_link import Section, pilot, subcenters
from .center_screen_experiment import SUPERVISION, link, load, original, read
from .geometry_reliability import variance_from_copies
from .pair_frame import source_order
from .range_experiment import write
from .sibling_position_channel import analyze
from .sibling_render_probe import decode_gaussians
from .sibling_geometry_audit import source_symbols


def combine_gains(copies, pilot_power, *, noise_from_gains=False):
    """Return the combined IQ and the complex noise power before averaging."""
    if len(copies) not in (1,2,3) or any(c.shape!=copies[0].shape for c in copies):
        raise ValueError('incomplete gain copies')
    power = variance_from_copies(torch.stack(copies)) if noise_from_gains else pilot_power
    return sum(copies[1:],copies[0])/len(copies), power


@torch.no_grad()
def setup(root, archive, seed, views, *, snr=10., gain_rounds=1, gain_code=None, gain_prior=None,
          noise_from_gains=False):
    if noise_from_gains and (gain_code is not None or gain_rounds < 2):
        raise ValueError('noise estimation requires repeated identical gain signals')
    start = time.monotonic()
    net, ranges, head, info = original(root)
    raw, degree, geom, grid, q, model, rec, code = truck(root)
    old = read(archive/'awgn10_2211/plan.json')
    if (info['checkpoint'] != old['upper'] or info['head'] != old['head'] or
            info['range_model'] != old['ranges'] or code != old['attribute_model'] or
            digest(archive/'details/final.pt') != old['details'] or
            hashlib.sha256(q.tobytes()).hexdigest() != old['tier_sha256']):
        raise ValueError('archived reference changed')
    ids, blocks, counts = source_order(q)
    tiers, exact = q[ids], grid[ids]/65535.
    path = archive/'attribute_cache.npz'
    if path.exists():
        with np.load(path) as saved:
            clean, gains = saved['codewords'], saved['gains']
    else:
        z, scales = source_symbols(raw, model, geom, q, rec['blocks_per_batch'], retained_only=True)
        clean, gains = z[ids], scales[blocks]
    if hashlib.sha256(clean.tobytes()).hexdigest() != old['attributes_sha256']:
        raise ValueError('attribute codewords differ')
    x, sizes, count = subcenters(grid, q)
    page = Section(sizes)
    batch = x, page, geom.span, geom.lower, count.float(), None
    draw = seed*64
    power = pilot(x, draw, snr)
    frame = np.r_[geom.lower.numpy(), geom.span.numpy()]
    table = net.root.dictionary()
    wave = world_signal(frame, net.root, table, draw+36, snr)
    lower = detail_network()
    lower.load_state_dict(load(archive/'details/final.pt'))
    wire = transmit_details(lower, ranges, analyze(exact, counts)[:8], counts, snr, draw+16)
    if gain_rounds not in (1, 2, 3):
        raise ValueError('invalid gain message count')
    if gain_code is None:
        g = lower[0].dictionary()
        copies = [gain_signal(gains, lower[0], g, draw+j, snr) for j in (37,33,34)[:gain_rounds]]
        sig,power = combine_gains(copies,power,noise_from_gains=noise_from_gains)
        if noise_from_gains:
            info = dict(info, gain_noise_power=power)
        decode_gain = gain_decode if gain_prior is None else gain_prior.receive
        received_gains = decode_gain(sig, lower[0], g, power/gain_rounds)
        gain_uses = sig.numel()//2*gain_rounds
    else:
        if gain_prior is not None:
            raise ValueError('gain prior requires original waveform')
        sender, receiver, identity = gain_code
        if identity != code:
            raise ValueError('wrong frozen attribute codec for gain code')
        sig = sender.send(torch.from_numpy(gains), snr, draw, gain_rounds)
        received_gains = receiver.receive(sig, (len(counts), 3), power, gain_rounds).numpy()
        gain_uses = len(sig)
    bounds = world_decode(wave, net.root, table, power)
    details = receive_details(lower, ranges, wire, counts, power)
    attributes, slots = attribute_observations(clean, ids, len(q), tiers, seed, snr)
    fields = dict(pilot=32, lower=len(wire), frame=wave.numel()//2, attributes=slots)
    base, _ = link(net, ranges, head, batch, snr, draw)
    xyz = reconstruct(base.numpy(), details, counts)
    if any(v != old['fields'][k] for k,v in fields.items()):
        raise ValueError('fixed payload cost changed')
    if gain_uses != old['fields']['gain']*gain_rounds:
        raise ValueError('unexpected gain payload length')
    fields['gain'] = gain_uses
    if (gain_code is None and gain_prior is None and gain_rounds == 1 and snr == 10. and seed == 2211
            and (archive/'inputs_2211.npz').is_file()):
        with np.load(archive/'inputs_2211.npz') as ref:
            for key, actual in (('two_checked', xyz), ('world', bounds), ('attributes', attributes),
                                ('gains', received_gains), ('counts', counts), ('tiers', tiers)):
                np.testing.assert_allclose(actual, ref[key], atol=2.e-6, rtol=0.)
    print('paired payload', seed, round(time.monotonic()-start, 1), flush=True)
    paired = renderer(root, raw, degree, rec, views)
    if views == len(old['views']):
        assert old['views'] == [t[0] for t in paired.targets]
        assert abs(paired.source_photo_psnr-old['source_photo_psnr']) < .0001
    print('source vs photo', paired.source_photo_psnr, round(time.monotonic()-start, 1), flush=True)

    def render(centers, *, bands=details, world=bounds, reference_bands=None, fraction=None):
        if centers is None:  # Evaluator-only XYZ16 reference, with the same received attributes.
            unit, world = exact, frame
        else:
            unit = reconstruct(centers.numpy(), bands, counts)
        if reference_bands is not None:
            baseline = reconstruct(centers.numpy(), reference_bands, counts)
        if fraction is not None:
            if (reference_bands is None or fraction.shape != (len(unit),)
                    or not np.all((fraction >= 0) & (fraction <= 1))):
                raise ValueError('expected one valid fraction per received Gaussian')
            unit = baseline + fraction[:, None]*(unit-baseline)
        message = received_scene(unit, world, received_gains, counts, tiers, attributes)
        decoded = decode_gaussians(message, model, power*.5)
        print('attributes decoded', round(time.monotonic()-start, 1), flush=True)
        quality = score(paired, decoded, unit, world, exact, frame)
        if reference_bands is not None:
            from .receiver_world_risk import correction_metrics
            target = exact*frame[3:]+frame[:3]
            quality['correction'] = correction_metrics(baseline*world[3:]+world[:3]-target,
                                                        unit*world[3:]+world[:3]-target)
        return quality
    return batch, torch.from_numpy(bounds[3:]), fields, render, info


@torch.no_grad()
def run(root, archive, out, stages, seed, views):
    dest = out/f'render_{seed}_{views}'
    dest.mkdir(exist_ok=True)
    batch, span, fixed, render, info = setup(root, archive, seed, views)
    for name in stages:
        path = dest/(name+'.json')
        if path.exists():
            raise FileExistsError(path)
        print('rendering', name, flush=True)
        if name in SUPERVISION or name == 'start':
            net, ranges, head, _ = original(root)
            checkpoint = info['checkpoint']
            if name != 'start':
                if read(out/name/'plan.json')['start'] != info:
                    raise ValueError('different starting model')
                saved = load(out/name/'best.pt')
                net.load_state_dict(saved['net'])
                head.load_state_dict(saved['head'])
                checkpoint = digest(out/name/'best.pt')
            centers, _, wave = link(net, ranges, head, batch, 10., seed*64, return_wave=True)
            upper = dict(upper_two=len(wave))
        else:
            from .center_refinement_experiment import render_prediction
            centers, upper, checkpoint = render_prediction(root, out, name, batch, span, seed*64)
        fields = dict(fixed, **upper)
        quality = render(centers)
        write(path, dict(model=checkpoint, name=name, seed=seed, snr=10., fields=fields,
                         scope='Truck shared tier layout, known block sizes', uses=sum(fields.values()), **quality))
        print(name, quality['source_psnr'], quality['photo_psnr'], sum(fields.values()), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--archive', type=Path, default=Path('output/center_full_render_truck_20261212'))
    p.add_argument('--seed', type=int, default=2211)
    p.add_argument('--views', type=int, default=8)
    p.add_argument('stages', nargs='+')
    args = p.parse_args()
    torch.set_num_threads(4)
    run(args.root, args.archive, args.out, args.stages, args.seed, args.views)
