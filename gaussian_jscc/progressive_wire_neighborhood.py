"""Train a causal neighborhood correction on top of frozen symbol restoration."""
import argparse
import math
from pathlib import Path
from statistics import fmean

import torch
from torch import nn

from .cli import device_for, seed_all
from .data import to_raw
from .modular_experiment import json_write
from .multiscene import manifest
from .pointnet_context import gather
from .progressive_attribute_channel import LayeredAttributeCodec, state_digest
from .progressive_attribute_evaluation import layout_for, render_metrics
from .progressive_attribute_experiment import cache_scene, save
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .progressive_photo_transfer import read
from .progressive_segment_noise_check import encode_batches
from .progressive_wire_restoration import FAMILY as POINTWISE_FAMILY
from .progressive_wire_restoration import TIERS, RestoredReceiver, prefix_batch, verify_sender
from .render_objective import spaced_indices
from .render_validation import append_json


FAMILY = 'progressive_wire_neighborhood_v1'
DONOR_CENSOR = .2
QUERY_DROPOUT = .1
METRICS = ('source_psnr', 'photo_psnr')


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


class NeighborhoodReceiver(RestoredReceiver):
    def __init__(self, baseline, pointwise_state):
        super().__init__(baseline)
        if any(not torch.equal(value, pointwise_state[name]) for name, value in self.state_dict().items()
               if not name.startswith('wire_restorers.')):
            raise ValueError('pointwise checkpoint already changed the original codec or sender prefix')
        self.load_state_dict(pointwise_state, strict=True)
        self.wire_context = nn.ModuleList(
            WireAttention(self.prefix_widths[tier], width, tier)
            for tier, width in enumerate(self.segment_widths, 1))
        self.eval().requires_grad_(False)

    def geometry(self, xyz, q):
        # Reuse the receiver's XYZ metric and candidates; the self estimate is separate.
        ids, valid, relative = self.neighbor.neighborhood(xyz, q > 0)
        own = torch.arange(q.shape[1], device=q.device)[None, :, None]
        return ids, valid & (ids != own), relative

    def correction(self, received, scales, q, tier, noise_std, geometry, *, donor_tiers=None, skip_queries=None):
        width = self.prefix_widths[tier]
        mask = self.symbol_mask(q, width)
        donor_mask = None if donor_tiers is None else self.symbol_mask(donor_tiers, width)
        delta = self.wire_context[tier-1](received[..., :width], mask, scales[:, :tier].log2(),
                                          noise_std, geometry, donor_mask=donor_mask, skip_queries=skip_queries)
        return (noise_std*delta).masked_fill((q < tier)[..., None], 0.)

    def refine(self, own, received, scales, q, noise_std, xyz):
        if noise_std == 0. or scales.shape[1] == 0:
            return own
        geometry = self.geometry(xyz, q)
        segments = [self.correction(received, scales, q, tier, noise_std, geometry)
                    for tier in range(1, scales.shape[1]+1)]
        return own + torch.cat(segments, -1)

    def restore(self, received, scales, q, noise_std, *, xyz=None):
        own = super().restore(received, scales, q, noise_std)
        return self.refine(own, received, scales, q, noise_std, xyz)

    def context_optimizer(self, tier, lr):
        self.eval().requires_grad_(False)
        head = self.wire_context[tier-1].train().requires_grad_(True)
        return torch.optim.Adam(head.parameters(), lr=lr)

    def fixed_digest(self):
        return state_digest({name: value for name, value in self.state_dict().items()
                             if not name.startswith('wire_context.')})


def train_symbols(model, wire, tier, snr, seed):
    device = next(model.parameters()).device
    signal, scales, q, xyz = prefix_batch(wire, tier, model.prefix_widths, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    received = model.transmit(signal, snr, generator=generator)
    sigma = (10**(-snr/10)/2)**.5
    geometry = model.geometry(xyz, q)
    censored = torch.rand(q.shape, device=device, generator=generator) < DONOR_CENSOR
    cap = torch.randint(tier, q.shape, device=device, generator=generator)
    donor_tiers = torch.where(censored, torch.minimum(cap, q), q)
    skip_queries = torch.rand(q.shape, device=device, generator=generator) < QUERY_DROPOUT
    delta = model.correction(received, scales, q, tier, sigma, geometry,
                             donor_tiers=donor_tiers, skip_queries=skip_queries)
    lo, hi = model.prefix_widths[tier-1:tier+1]
    active = q >= tier
    own = model.restore_segment(received, scales, tier, sigma)
    target = signal[..., lo:hi][active]
    baseline_mse = (own[active]-target).square().mean()
    loss = ((own+delta)[active]-target).square().mean()
    loss.backward()
    return dict(context_mse=float(loss.detach()), pointwise_mse=float(baseline_mse))


@torch.no_grad()
def decode_pair(model, encoded, tier, scene, snr, seed):
    """Use exactly one noisy observation per block for both receiver modes."""
    device = next(model.parameters()).device
    sigma = 0. if seed is None else (10**(-snr/10)/2)**.5
    generator = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    rows = {'pointwise': [], 'neighbor': []}
    squared = dict.fromkeys(rows, 0.)
    count = 0
    for batch in encoded:
        signal, scales, q, xyz = prefix_batch(batch, tier, model.prefix_widths, device)
        received = model.transmit(signal, snr, noiseless=seed is None, generator=generator)
        own = RestoredReceiver.restore(model, received, scales, q, sigma)
        restored = model.refine(own, received, scales, q, sigma, xyz)
        active = q > 0
        count += int(active.sum())*signal.shape[-1]
        versions = [('pointwise', own)] if seed is None else [('pointwise', own), ('neighbor', restored)]
        for name, symbols in versions:
            # Both paths share the original channel and semantic decoding.
            y, _ = LayeredAttributeCodec.receive(model, symbols, scales, q, xyz, snr)
            pred = model.semantic.decode(y, active, xyz)[active]
            rows[name].append(to_raw(pred, scene.geometry, model).cpu())
            squared[name] += float((symbols-signal)[active].square().sum())
        if seed is None:
            torch.testing.assert_close(own, restored, atol=0., rtol=0.)
    decoded = {name: torch.cat(raw) for name, raw in rows.items() if raw}
    errors = {name: squared[name]/count for name in decoded}
    return decoded, errors


def evaluate(model, scene, encoded, settings, views):
    model.eval().set_scene_geometry(scene.geometry)
    pool = scene.val_cameras if scene.spec['role'] == 'train' else scene.test_cameras
    cameras = [pool[i] for i in spaced_indices(len(pool), views)]
    images = [str(c.image_name) for c in cameras]
    summary = {}
    for tier in TIERS:
        raw, _ = decode_pair(model, encoded, tier, scene, settings.snr, None)
        finite = render_metrics(raw['pointwise'], model, scene, cameras, None)
        del raw
        trials = []
        for trial in range(settings.trials):
            seed = settings.seed+1000+trial
            raw, errors = decode_pair(model, encoded, tier, scene, settings.snr, seed)
            scores = {name: render_metrics(value, model, scene, cameras, None) for name, value in raw.items()}
            trials.append(dict(seed=seed, symbol_mse=errors, renders=scores))
            del raw
        means = {name: {key: fmean(r['renders'][name][key] for r in trials) for key in METRICS}
                 for name in ('pointwise', 'neighbor')}
        errors = {name: fmean(r['symbol_mse'][name] for r in trials) for name in means}
        summary[str(tier)] = dict(finite=finite, awgn=means, trials=trials, symbol_mse=errors,
            psnr_delta_db={k: means['neighbor'][k]-means['pointwise'][k] for k in METRICS},
            noise_gap_db={name: {k: finite[k]-means[name][k] for k in METRICS} for name in means})
        photo_delta = summary[str(tier)]['psnr_delta_db']['photo_psnr']
        print(f'{scene.name} q{tier}: photo PSNR {photo_delta:+.3f} dB; symbol MSE '
              f'{errors["pointwise"]:.6g} -> {errors["neighbor"]:.6g}', flush=True)
    return dict(scope='validation' if scene.spec['role'] == 'train' else 'test', views=images, tiers=summary)


def scene_wires(item, parent, baseline, model, out, settings):
    scene = endpoint_scene(item, parent, baseline, out, stream_images=True)
    cached = cache_scene(baseline, scene)['batches']
    layouts = layout_for(scene, 3, settings.seed, layers=3)
    encoded = encode_batches(baseline, scene, cached, layouts, settings.snr)
    verify_sender(model, baseline, scene, cached, encoded, settings.snr)
    return scene, encoded


def load_source(checkpoint, override):
    pointwise = torch.load(checkpoint, map_location='cpu', weights_only=True)
    plan, progress = pointwise['plan'], pointwise['progress']
    index = progress['phase']
    phases = plan['phases']
    if (pointwise['family'] != POINTWISE_FAMILY or index != 2 or phases[index][:2] != ['symbols', 3]
            or progress['phase_step'] != phases[index][2]):
        raise ValueError('use the completed symbols_q3.pt before render adaptation')
    source = Path(override or plan['source_run']).resolve()
    baseline, parent, settings, identity = load_endpoint(source)
    if identity != plan['source_codec_id']:
        raise ValueError('original sender differs from the pointwise checkpoint')
    return source, baseline, parent, settings, pointwise['state']


def run(args):
    checkpoint, out = args.pointwise_checkpoint.resolve(), args.out.resolve()
    source, baseline, parent, settings, state = load_source(checkpoint, args.run)
    if any(out.is_relative_to(root) or root.is_relative_to(out) for root in (source, checkpoint.parent.parent)):
        raise ValueError('use a separate output directory')
    device = device_for(args.device)
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    model = NeighborhoodReceiver(baseline, state).to(device)
    del state
    fixed_id = model.fixed_digest()
    baseline.to(device).eval().requires_grad_(False)
    lookup = {item['name']: item for item in manifest(args.manifest)}
    specs = []
    for item in parent['selected_scenes']:
        name = item['name']
        match = lookup[name]
        if match['role'] != item['role'] or any(not Path(match[k]).exists() for k in ('source', 'ply')):
            raise ValueError(f'invalid paths or role for {name}')
        specs.append(dict(item, source=match['source'], ply=match['ply']))
    train = [s['name'] for s in specs if s['role'] == 'train']
    if not train or args.steps_per_tier % len(train):
        raise ValueError('steps must be divisible by the number of training scenes')
    plan = dict(version=FAMILY, source_run=str(source), pointwise_checkpoint=str(checkpoint),
                pointwise_state_id=fixed_id, selected_scenes=specs, snr=settings.snr, seed=settings.seed,
                trials=settings.trials, views=args.views, steps_per_tier=args.steps_per_tier,
                blocks_per_step=args.blocks_per_step, lr=args.lr, donor_censor=DONOR_CENSOR,
                query_dropout=QUERY_DROPOUT, rate_complex_symbols=list(baseline.layer_config.rates),
                objective='MSE to normalized symbols actually sent; only the neighborhood head is trained',
                evaluation='paired diagnostic with fixed received symbols and decoded digital side information')
    latest = out/'checkpoints/latest.pt'
    log = out/'loss.jsonl'
    saved = None
    progress = dict(step=0)
    if args.resume:
        if read(out/'plan.json') != plan:
            raise ValueError('different experiment plan')
        if (out/'complete.json').exists():
            return
        if latest.is_file():
            saved = torch.load(latest, map_location='cpu', weights_only=True)
            if saved['plan'] != plan:
                raise ValueError('checkpoint differs from its plan')
            model.load_state_dict(saved['state'], strict=True)
            progress = saved['progress']
            if model.fixed_digest() != fixed_id:
                raise ValueError('checkpoint changed the frozen pointwise receiver or sender')
        rows = log.read_text(encoding='utf-8').splitlines() if log.is_file() else []
        if len(rows) < progress['step']:
            raise ValueError('training log is shorter than the checkpoint')
        if len(rows) > progress['step']:
            temporary = log.with_suffix('.tmp')
            temporary.write_text(''.join(line+'\n' for line in rows[:progress['step']]), encoding='utf-8')
            temporary.replace(log)
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', plan)
    scenes = {item['name']: scene_wires(item, parent, baseline, model, out, settings)
              for item in specs if item['role'] == 'train'}
    total = args.steps_per_tier*len(TIERS)
    if not 0 <= progress['step'] <= total:
        raise ValueError('checkpoint step is outside the training schedule')
    for step in range(progress['step'], total):
        tier, visit = divmod(step, args.steps_per_tier)
        tier += 1
        if visit == 0 or step == progress['step']:
            optimizer = model.context_optimizer(tier, args.lr)
            if saved is not None and visit != 0:
                optimizer.load_state_dict(saved['optimizer'])
            saved = None
        name = train[visit % len(train)]
        scene, encoded = scenes[name]
        model.set_scene_geometry(scene.geometry)
        seed = settings.seed+1000003*(step+1)
        sampler = torch.Generator().manual_seed(seed)
        batch = encoded[int(torch.randint(len(encoded), (), generator=sampler))]
        indices = torch.randperm(len(batch[2]), generator=sampler)[:args.blocks_per_step]
        optimizer.zero_grad(set_to_none=True)
        metrics = train_symbols(model, tuple(v[indices] for v in batch), tier, settings.snr, seed)
        torch.nn.utils.clip_grad_norm_(model.wire_context[tier-1].parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        append_json(log, dict(step=step+1, tier=tier, scene=name, **metrics))
        if visit == 0 or (visit+1) % 50 == 0 or visit+1 == args.steps_per_tier:
            save(latest, model, optimizer, dict(step=step+1), plan, {})
            print(f'q{tier} {visit+1}/{args.steps_per_tier} {name}: {metrics}', flush=True)
    if model.fixed_digest() != fixed_id:
        raise RuntimeError('the pointwise receiver or original codec changed during training')
    results = {}
    for item in specs:
        name = item['name']
        scene, encoded = scenes[name] if name in scenes else scene_wires(item, parent, baseline, model, out, settings)
        results[name] = evaluate(model, scene, encoded, settings, args.views)
        json_write(out/'paired.json', results)
    save(out/'checkpoints/final.pt', model, None, dict(step=total), plan, {})
    json_write(out/'complete.json', dict(status='complete', step=total, codec_id=model.identity()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pointwise-checkpoint', 'manifest', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--run', type=Path, help='override the location of the original photo-branch run')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--steps-per-tier', type=int, default=400)
    parser.add_argument('--blocks-per-step', type=int, default=16)
    parser.add_argument('--views', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    if min(arguments.steps_per_tier, arguments.blocks_per_step, arguments.views) <= 0 or not (
            math.isfinite(arguments.lr) and arguments.lr > 0.):
        parser.error('steps, batch size, view count and learning rate must be positive')
    run(arguments)
