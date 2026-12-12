"""Paired Truck renders with a frozen attribute model and physical AWGN on all fields."""
import argparse
from pathlib import Path

import torch

from .center_detail import transmit_details
from .center_full_render import digest
from .center_link import pilot, send, transmit
from .center_refinement_experiment import Reception, estimate, parent, restored
from .center_reliability import evidence, third_round
from .center_screen_experiment import load, read
from .center_screen_render import setup
from .gain_rounds import GainCode, GainPrior
from .geometry_rounds import (RangeEvidence, detail_heads, detail_rounds, modes, range_round,
                              receive_scales, recover, repeated_ranges)
from .lower_experiment import scene
from .lower_jscc import decode, network, supplement
from .lower_precision import ScalePrecision
from .range_experiment import write


def upper_models(root, upper):
    frozen, _, anchor = parent(root, upper)
    return *frozen[:3], restored(upper, 'budget', anchor)


@torch.no_grad()
def upper_pair(root, upper, batch, span, db, seed, *, rx_power=None, models=None):
    net, ranges, head, fine = upper_models(root, upper) if models is None else models
    x, page = batch[:2]
    power = pilot(x, seed, db) if rx_power is None else rx_power
    tables = net.tables()
    streams = transmit(net, ranges, page, x, tables, db)
    wave = send(page, streams, 'joint', 9, True, seed, db)
    third = third_round(page, streams, 9, seed, db)
    table = fine.curve.dictionary()
    results = {}
    for tag, extra in [('base', None), ('upper', third)]:
        obs = evidence(net, ranges, page, tables, wave, power, 9, extra)
        rec = Reception(obs.fuse(head)[0], obs.tree, obs.direct, span, power)
        pred, n = estimate(fine, fine, rec, batch, db, seed, 6, (table, table))
        sizes = dict(upper_two=len(wave), refinement=n)
        if extra is not None:
            sizes['upper_third'] = len(extra)
        results[tag] = pred.center, sizes
    return results, ranges


def load_lower(lower):
    net, scale = network(), ScalePrecision()
    net.load_state_dict(load(lower/'learned/final.pt'))
    scale.load_state_dict(load(lower/'precision/best.pt'))
    return net.eval(), scale.eval()


def receivers(net, out, lower):
    third = RangeEvidence()
    heads = detail_heads(net)
    if (read(out/'details/plan.json')['base'] != digest(lower/'learned/final.pt') or
            read(out/'scale/plan.json')['scale'] != digest(lower/'precision/best.pt')):
        raise ValueError('different parent waveform')
    third.load_state_dict(load(out/'scale/best.pt'))
    heads.load_state_dict(load(out/'details/best.pt'))
    return third.eval(), heads.eval()


def enhanced(name, net, scale, ranges, heads, third, values, counts, wire, extra, power,
             db, draw, costs, scale_prior=None):
    model, msg = None, None
    if name == 'repeat_scale':
        msg = repeated_ranges(ranges, values, counts, db, draw+48)
    elif name == 'scale' or name in modes():
        model = third
        msg = range_round(model, values, counts, db, draw+48)
    elif name != 'global':
        raise ValueError('unknown stage')
    logs = receive_scales(ranges, scale, wire, counts, power, extra, msg, model, prior=scale_prior)
    if msg is not None:
        costs['range_third'] = len(msg)
    options = {}
    if name in modes():
        profile, n, repeat = modes()[name]
        messages = detail_rounds(net, heads, values, counts, db, draw+100000000,
                                 profile, rounds=n, repeat=repeat)
        for i, x in enumerate(messages, 2):
            costs[f'detail_round_{i}'] = len(x)
        options = dict(heads=heads, messages=messages, profile=profile, repeat=repeat)
    return recover(net, wire, counts, power, logs, **options)


@torch.no_grad()
def run(root, archive, upper, lower, out, stages, seed, views, db, gain_rounds,
        learned_gain, prior, calibrate_scale):
    suffix = f'_gain{gain_rounds}' if gain_rounds > 1 else ''
    gain_code = None
    if learned_gain:
        suffix = f'_learned_gain{gain_rounds}'
        tx, rx = GainCode().eval(), GainCode().eval()
        for endpoint in (tx, rx):
            endpoint.load_state_dict(load(out/'gains/best.pt'))
        gain_code = tx, rx, read(out/'gains/plan.json')['attribute_model']
    gain_prior = None
    if prior:
        gain_prior = GainPrior(**load(out/'gains/prior.pt'))
        suffix = f'_prior_gain{gain_rounds}'
    scale_prior = None
    if calibrate_scale:
        if any(name in ('base','upper','xyz16') for name in stages):
            raise ValueError('range prior requires joint range reception')
        suffix += '_prior_scale'
        scale_prior = load(out/'scale/prior.pt')
    dest = out/(f'render_{db:g}_{seed}_{views}' + suffix)
    dest.mkdir(parents=True, exist_ok=True)
    batch, span, fixed, render, info = setup(root, archive, seed, views, snr=db,
                                            gain_rounds=gain_rounds, gain_code=gain_code, gain_prior=gain_prior)
    draw = seed*64
    power = pilot(batch[0], draw, db)
    pairs, ranges = upper_pair(root, upper, batch, span, db, draw)
    values, counts, _ = scene(root, 'truck', 'teacher', 0)
    net, scale = load_lower(lower)
    if read(lower/'precision/plan.json')['range_model'] != info['range_model']:
        raise ValueError('range model mismatch')
    wire = transmit_details(net, ranges, values, counts, db, draw+16)
    extra = supplement(scale, values, counts, 3, db, draw+40)
    if len(wire) != fixed['lower']:
        raise ValueError('lower budget changed')
    fixed['range_refinement'] = len(extra)
    if any(name in pairs for name in stages):
        base = decode(net, ranges, wire, counts, power, precision=scale, extra=extra, k=3)
    for name in stages:
        path = dest/(name+'.json')
        if path.exists():
            raise FileExistsError(path)
        print('rendering', db, seed, name, flush=True)
        record = dict(name=name, seed=seed, snr=db, pilot=power, attribute_condition=10., gain_rounds=gain_rounds,
                      parent=digest(upper/'budget/best.pt'), model=digest(lower/'learned/final.pt'),
                      precision=digest(lower/'precision/best.pt'), uses=None)
        if learned_gain:
            record['gain_model'] = digest(out/'gains/best.pt')
        if prior:
            record['gain_prior'] = digest(out/'gains/prior.pt')
        if name == 'xyz16':
            quality = render(None)
            record['scope'] = 'Evaluator only, exact XYZ16 and received attributes'
        else:
            upper_third = name == 'upper' or name.startswith('upper_')
            centers, fields = pairs['upper' if upper_third else 'base']
            costs = dict(fixed, **fields)
            if name in pairs:
                bands = base
            else:
                third, heads = receivers(net, out, lower)
                if read(out/'scale/plan.json')['ranges'] != info['range_model']:
                    raise ValueError('different scale encoder')
                variant = name.removeprefix('upper_')
                bands = enhanced(variant, net, scale, ranges, heads, third, values, counts,
                                 wire, extra, power, db, draw, costs, scale_prior)
                if calibrate_scale:
                    record['scale_prior'] = digest(out/'scale/prior.pt')
                if variant not in ('global', 'repeat_scale'):
                    record['third_scale'] = digest(out/'scale/best.pt')
                if variant in modes():
                    record['displacement_profile'] = modes()[variant]
                    if not modes()[variant][2]:
                        record['detail_model'] = digest(out/'details/best.pt')
            quality = render(centers, bands=bands)
            record.update(scope='Truck shared tier order and known block sizes',
                          fields=costs, uses=sum(costs.values()))
        write(path, dict(record, **quality))
        print(name, quality['source_psnr'], quality['photo_psnr'], record['uses'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=Path('output/center_full_render_truck_20261212'))
    parser.add_argument('--upper', type=Path, default=Path('output/center_screen_stages_20261212'))
    parser.add_argument('--lower', type=Path, default=Path('output/lower_jscc_truck_playroom_20261212'))
    parser.add_argument('--seed', type=int, default=2211)
    parser.add_argument('--views', type=int, default=8)
    parser.add_argument('--snr', type=float, required=True)
    parser.add_argument('--gain-rounds', type=int, default=1, choices=(1, 2, 3))
    control = parser.add_mutually_exclusive_group()
    control.add_argument('--learned-gain', action='store_true')
    control.add_argument('--prior', action='store_true')
    parser.add_argument('--scale-prior', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    variants = ['global', 'scale', 'repeat_scale', *modes()]
    parser.add_argument('stages', nargs='+',
                        choices=['base', 'upper', 'xyz16', *variants, *('upper_'+s for s in variants)])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.root, args.archive, args.upper, args.lower, args.out, args.stages,
        args.seed, args.views, args.snr, args.gain_rounds, args.learned_gain, args.prior, args.scale_prior)
