"""Fit a standalone 48-complex-symbol codec for the frozen clean attributes."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import torch
from torch import nn

from .cli import device_for, seed_all
from .data import to_raw
from .modular_checkpoint import restore_rng
from .modular_experiment import json_write
from .perceptual_metrics import LPIPSEvaluator
from .position_delivery import delivered_positions
from .progressive_attribute_channel import (SINGLE48_RATES, LayeredAttributeCodec, configure_stage,
                                            frozen_digest)
from .progressive_attribute_evaluation import assess, decode_cached, layout_for, render_metrics
from .progressive_attribute_experiment import cache_scene, save, train_update
from .progressive_attribute_joint import read_endpoint
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .refinement_views import RefinementViewCycle
from .render_validation import append_json
from .rendering import RenderReference
from .successive_channel import ChannelMapping


class CleanAttributes(nn.Module):
    """Use the source codec as the sender's frozen transform to 56 clean attributes."""

    def __init__(self, source):
        super().__init__()
        self.source = source.eval().requires_grad_(False)
        self.cfg = replace(source.cfg, latent_dim=source.cfg.attr_dim)
        self.arm = 'clean_decoded_attributes'

    @property
    def attr_mean(self):
        return self.source.attr_mean

    @property
    def attr_std(self):
        return self.source.attr_std

    def set_scene_geometry(self, geometry):
        self.source.set_scene_geometry(geometry)

    def encode(self, features, active):
        return self.source(features, active)[..., 3:].masked_fill(~active[..., None], 0)

    def decode(self, attributes, active, xyz):
        return torch.cat((xyz, attributes.masked_fill(~active[..., None], 0)), -1)


class AdditiveChannelMapping(nn.Module):
    """Start from a reversible linear map and train a correction over all slots."""

    def __init__(self, projection, hidden, *, with_scale=False):
        super().__init__()
        self.register_buffer('projection', projection.contiguous())
        self.correction = ChannelMapping(projection.shape[0]+int(with_scale), projection.shape[1], hidden)
        nn.init.zeros_(self.correction.readout[-1].weight)
        nn.init.zeros_(self.correction.readout[-1].bias)

    def forward(self, inputs, snr):
        return inputs[..., :self.projection.shape[0]] @ self.projection + self.correction(inputs, snr)


def single_codec(base, seed):
    config = replace(base.layer_config, rates=SINGLE48_RATES,
                     neighbor_mixed_only=False, q2_proxy_samples=0, uniform_q1_receiver='none')
    model = LayeredAttributeCodec(CleanAttributes(base.semantic), config)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    matrix = torch.randn(model.prefix_widths[-1], model.cfg.latent_dim, dtype=torch.float64, generator=generator)
    projection = torch.linalg.qr(matrix).Q.float()
    model.encoders[0] = AdditiveChannelMapping(projection.T, config.hidden)
    model.decoders[0] = AdditiveChannelMapping(projection, config.hidden, with_scale=True)
    return model


@torch.no_grad()
def prepare_scene(model, scene, settings):
    """Keep delivered XYZ and anchor both the attribute and render targets to the clean decode."""
    cache = cache_scene(model, scene, local_response=True)
    device = next(model.parameters()).device
    model.set_scene_geometry(scene.geometry)
    raw = []
    width = scene.groups[0].shape[-1]
    for data, ids in zip(cache['training_batches'], scene.group_ids):
        data[..., 3:width].copy_(data[..., width:width+model.cfg.latent_dim])
        features, active = data[..., :width].to(device), (ids >= 0).to(device)
        clean = data[..., width:width+model.cfg.latent_dim].to(device)
        xyz = delivered_positions(features[..., :3], active.long(), model.cfg)
        raw.append(to_raw(model.semantic.decode(clean, active, xyz)[active], scene.geometry, model).cpu())
    scene.reference = RenderReference(torch.cat(raw), scene.degree, scene.white_background, 'source')
    return cache


@torch.no_grad()
def initial_reference(model, scene, cache, settings):
    layouts = layout_for(scene, 1, settings.seed, layers=1)
    finite, _ = decode_cached(model, scene, cache['batches'], layouts, settings.snr,
                              settings.seed+1000, noiseless=True)
    clean = scene.reference.raw
    torch.testing.assert_close(finite, clean, rtol=2e-5, atol=2e-5)
    scores = render_metrics(finite, model, scene, scene.val_cameras, None)
    return dict(raw_max_error=float((finite-clean).abs().max()), photo_psnr=scores['photo_psnr'],
                clean_render_mse=scores['source_mse'], views=[v['view'] for v in scores['views']])


def compare(scene, measured, archived, settings, clean):
    data = {}
    for path in ('finite_noiseless', 'awgn'):
        selected = sorted((r for r in measured if r['path'] == path), key=lambda r: r['trial'])
        if [r['trial'] for r in selected] != list(range(settings.trials if path == 'awgn' else 1)):
            raise RuntimeError('missing single-tier trials')
        source = [archived[3, path, r['trial']] for r in selected]
        for a, b in zip(source, selected):
            if (a['seed'] != b['seed'] or a['snr_db'] != b['snr_db'] or
                    [v['view'] for v in a['views']] != [v['view'] for v in b['views']] or
                    a['packet_measured']['payload_complex_symbols'] != 48*len(scene.raw) or
                    b['packet_measured']['payload_complex_symbols'] != 48*len(scene.raw) or
                    a['packet_measured']['xyz_bytes'] != b['packet_measured']['xyz_bytes']):
                raise RuntimeError('mismatched budget, seed, positions or cameras')
        fields = ('photo_psnr', 'source_psnr', 'photo_ssim', 'source_ssim', 'photo_lpips', 'source_lpips')
        metrics = {}
        for key in fields:
            if key in selected[0]:
                a, b = [fmean(r[key] for r in group) for group in (source, selected)]
                metrics[key] = dict(progressive48=a, single48=b, delta=b-a)
        item = dict(metrics=metrics, single_vs_clean_rgb_mse=fmean(r['versus_clean_mse'] for r in selected),
                    paired_photo_psnr=[b['photo_psnr']-a['photo_psnr'] for a, b in zip(source, selected)])
        if path == 'awgn':
            item['single_vs_finite_rgb_mse'] = fmean(r['versus_finite_mse'] for r in selected)
        for label, rows in (('progressive48', source), ('single48', selected)):
            item[label+'_channel_uses'] = fmean(r['accounting']['total_channel_uses'] for r in rows)
            if path == 'awgn':
                successes = [r['actual_delivery']['metrics']['photo_psnr'] for r in rows
                             if r['actual_delivery']['status'] == 'success']
                item[label+'_actual'] = dict(successes=len(successes), attempts=len(rows),
                                             photo_psnr=fmean(successes) if successes else None)
        data[path] = item
    return dict(clean_photo_psnr=clean['photo_psnr'], clean_source_psnr=clean['source_psnr'], **data)


def main(args):
    run, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('use a separate output directory')
    base, parent, settings, identity = load_endpoint(run)
    if 'clean_photo_supervision' not in parent:
        raise ValueError('expected the completed photo-anchored endpoint')
    specs = parent['selected_scenes']
    training = [s for s in specs if s['role'] == 'train']
    counts = (args.clean_steps, args.bootstrap_steps, args.render_steps)
    if (args.clean_steps < len(training) or args.clean_steps >= args.bootstrap_steps or args.render_steps < 1 or
            args.clean_steps % len(training) or any(x % (2*len(training)) for x in
                                                   (args.bootstrap_steps-args.clean_steps, args.render_steps))):
        raise ValueError(f'balanced clean and AWGN budgets required, got {counts}')
    settings.__dict__.update(parent['render_weights'])
    settings.grouped_attribute_supervision = False
    settings.record_symbol_diagnostics = False
    settings.local_response_weight = parent['local_response']['weight']
    scales = parent['attribute_supervision']['scales']
    device = device_for(args.device)
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    model = single_codec(base, settings.seed)
    total = args.bootstrap_steps + args.render_steps
    bootstrap_lr, render_lr = 1e-4, 1e-5
    with (run/'checkpoints/final.pt').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    plan = json.loads(json.dumps(dict(version='single_rate_attributes48_v1', source_run=str(run),
        source_codec_id=identity, source_checkpoint_sha256=digest, channel=model.layer_config.to_dict(),
        semantic_slot=parent['semantic_slot'], selected_scenes=specs, scene_records=parent['scene_records'],
        evaluation=vars(settings), attribute_scales=scales, clean_steps=args.clean_steps,
        bootstrap_steps=args.bootstrap_steps, render_steps=args.render_steps, bootstrap_lr=bootstrap_lr,
        render_lr=render_lr, objective='transmission and render losses target the frozen clean decode',
        initialization='96x56 orthonormal columns and transpose; learned residuals start at zero',
        schedule='clean initialization, then equal per-scene finite noiseless and 10 dB AWGN updates',
        cost_unit='complex_channel_use_per_delivery')))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if args.resume:
        if json.loads((out/'plan.json').read_text(encoding='utf8')) != plan:
            raise ValueError('resume plan differs')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', plan)

    model.to(device)
    latest = out/'checkpoints/latest.pt'
    saved = torch.load(latest, map_location='cpu', weights_only=True) if args.resume and latest.exists() else None
    progress = dict(step=0, cycles={}) if saved is None else saved['progress']
    step = progress['step']
    optimizer = configure_stage(model, 1, bootstrap_lr if step <= args.bootstrap_steps else render_lr)
    frozen = frozen_digest(model)
    if saved is not None:
        if saved['plan'] != plan or not 0 <= step <= total:
            raise ValueError('checkpoint does not match the single-rate experiment')
        model.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optimizer'])
        if frozen_digest(model) != frozen or bool(model.neighbor_enabled):
            raise ValueError('frozen semantic state changed')

    scenes, caches, cycles = {}, {}, {}
    verification_file = out/'initial_noiseless.json'
    verification = json.loads(verification_file.read_bytes()) if verification_file.is_file() else {}
    if step < total:
        for spec in training:
            name = spec['name']
            scene = endpoint_scene(spec, parent, model, out, stream_images=True)
            for camera in scene.cameras:
                del camera.original_image
            scenes[name] = scene
            caches[name] = prepare_scene(model, scene, settings)
            if step == 0 and name not in verification:
                verification[name] = initial_reference(model, scene, caches[name], settings)
                json_write(verification_file, verification)
                print(f'{name} initial finite-noiseless clean render MSE '
                      f'{verification[name]["clean_render_mse"]:.4g}', flush=True)
            for phase in ('bootstrap', 'render'):
                key = phase+'/'+name
                cycles[key] = RefinementViewCycle(scene.record['train_view_names'], settings.seed, name,
                                                 3, progress['cycles'].get(key))
            print(f'{name}: loaded {len(scene.raw)} Gaussians and fixed clean targets', flush=True)
    del base

    log = out/'metrics/loss.jsonl'
    log.parent.mkdir(exist_ok=True)
    if args.resume and log.exists():
        lines = log.read_bytes().splitlines(keepends=True)
        if len(lines) < step:
            raise ValueError('missing training history before checkpoint')
        tmp = log.with_suffix('.tmp')
        tmp.write_bytes(b''.join(lines[:step]))
        tmp.replace(log)
    if saved is not None:
        restore_rng(saved['rng'])
    del saved

    for current in range(step+1, total+1):
        phase = 'bootstrap' if current <= args.bootstrap_steps else 'render'
        if current == args.bootstrap_steps+1:
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=render_lr)
        within = current if phase == 'bootstrap' else current-args.bootstrap_steps
        visit, index = divmod(within-1, len(training))
        name = training[index]['name']
        scene, cycle = scenes[name], cycles[phase+'/'+name]
        cameras = [scene.cameras[i] for i in cycle.next(settings.views_per_step)]
        noiseless = current <= args.clean_steps or visit % 2 == 0
        path = 'finite_noiseless' if noiseless else 'awgn'
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = train_update(model, scene, caches[name], dict(stage=1, phase=phase),
            visit+1, cameras, scales, settings, index, global_step=current, noiseless=noiseless)
        if not math.isfinite(float(loss)):
            raise RuntimeError('nonfinite single-rate loss')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        append_json(log, dict(step=current, phase=phase, path=path, scene=name, scene_visit=visit+1,
                             loss=float(loss), grad_norm=float(norm), **metrics))
        if current == 1 or current % (50 if phase == 'bootstrap' else 10) in (0, len(training)):
            print(f'{phase} step={current}/{total} {name} {path} loss={float(loss):.6g}', flush=True)
        if current % 100 == 0 or current in (args.clean_steps, args.bootstrap_steps, total):
            progress.update(step=current, cycles={key: cycle.state_dict() for key, cycle in cycles.items()})
            save(latest, model, optimizer, progress, plan, scales)
        if current == args.bootstrap_steps:
            save(out/'checkpoints/bootstrap_end.pt', model, optimizer, progress, plan, scales)

    if frozen_digest(model) != frozen:
        raise RuntimeError('frozen semantic weights changed during channel training')
    save(out/'checkpoints/final.pt', model, optimizer, progress, plan, scales)
    if step < total:
        del scene
    del scenes, caches
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    perceptual = LPIPSEvaluator(device) if settings.lpips else None
    results = {}
    for spec in specs:
        scene = endpoint_scene(spec, parent, model, out, stream_images=True)
        cached = cache_scene(model, scene)['batches']
        clean, archived = read_endpoint(run, scene.name, identity, settings, parent['scene_records'][scene.name])
        rows = assess(model, scene, cached, settings, out/'evaluation'/scene.name,
                      scope='test', layers=(1,), perceptual=perceptual, actual=True, paired_reconstruction=True)
        results[scene.name] = compare(scene, rows, archived, settings, clean)
        json_write(out/'paired_results.json', results)
        del scene, cached
    json_write(out/'complete.json', dict(status='complete', step=total, codec_id=model.identity()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clean-steps', type=int, default=400)
    parser.add_argument('--bootstrap-steps', type=int, default=8000)
    parser.add_argument('--render-steps', type=int, default=500)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
