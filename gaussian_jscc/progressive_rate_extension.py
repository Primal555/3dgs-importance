"""Fit one eight-symbol enhancement on top of a completed 48-symbol codec."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from .cli import device_for, seed_all
from .modular_checkpoint import restore_rng
from .modular_experiment import json_write
from .perceptual_metrics import LPIPSEvaluator
from .position_delivery import delivered_positions
from .progressive_attribute_channel import (EXTENDED_RATES, configure_stage, frozen_digest,
                                            LayeredAttributeCodec, load_semantic_slot, state_digest)
from .progressive_attribute_evaluation import assess
from .progressive_attribute_experiment import cache_scene, save, train_update
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .refinement_views import RefinementViewCycle
from .render_validation import append_json


def extend_codec(base):
    config = base.layer_config
    if not config.neighbor_mixed_only or base.q1_receiver is not None:
        raise ValueError('the rate extension requires the mixed-only receiver endpoint')
    model = LayeredAttributeCodec(base.semantic, replace(config, rates=EXTENDED_RATES))
    state = base.state_dict()
    # Keep the existing receiver inputs at their original coordinates in the longer
    # vector: latent | signal | mask | SNR. The added slots have zero weights.
    key = 'neighbor.input.0.weight'
    weight = state[key]
    latent = base.cfg.latent_dim
    original, extended = base.prefix_widths[-1], model.prefix_widths[-1]
    expanded = weight.new_zeros(weight.shape[0], latent + 2*extended + 1)
    expanded[:, :latent+original] = weight[:, :latent+original]
    expanded[:, latent+extended:latent+extended+original] = weight[:, latent+original:-1]
    expanded[:, -1] = weight[:, -1]
    state[key] = expanded
    added = ('encoders.3.', 'decoders.3.')
    mismatch = model.load_state_dict(state, strict=False)
    if mismatch.unexpected_keys or set(mismatch.missing_keys) != {
            key for key in model.state_dict() if key.startswith(added)}:
        raise RuntimeError('the 56-symbol model did not inherit every prefix weight')
    final = model.decoders[-1].readout[-1]
    torch.nn.init.zeros_(final.weight)
    torch.nn.init.zeros_(final.bias)
    return model


@torch.no_grad()
def check_prefix(base, model, scene, cached, settings):
    device = next(model.parameters()).device
    base.eval(); model.eval()
    base.set_scene_geometry(scene.geometry)
    model.set_scene_geometry(scene.geometry)
    data = cached[0].to(device)
    features, latent = data[..., :59], data[..., 59:]
    q48 = (scene.group_ids[0] >= 0).long().to(device)*3
    q56 = q48 + (q48 > 0)
    xyz = delivered_positions(features[..., :3], q48, model.cfg)
    sent48, scales48 = base.encode(latent, q48, settings.snr)
    sent56, scales56 = model.encode(latent, q56, settings.snr)
    torch.testing.assert_close(sent56[..., :96], sent48, atol=0, rtol=0)
    torch.testing.assert_close(scales56[:, :3], scales48, atol=0, rtol=0)
    for noiseless in (True, False):
        rng = torch.Generator(device=device).manual_seed(settings.seed)
        received48 = base.transmit(sent48, settings.snr, noiseless=noiseless, generator=rng)
        rng.manual_seed(settings.seed)
        received56 = model.transmit(sent56, settings.snr, noiseless=noiseless, generator=rng)
        torch.testing.assert_close(received56[..., :96], received48, atol=0, rtol=0)
        y48, _ = base.receive(received48, scales48, q48, xyz, settings.snr)
        inherited, _ = model.receive(received56[..., :96], scales56[:, :3], q48, xyz, settings.snr)
        torch.testing.assert_close(inherited, y48, atol=0, rtol=0)


def paired_results(rows, trials, count):
    paired = []
    for path in ('finite_noiseless', 'awgn'):
        index = {(r['layer'], r['trial']): r for r in rows if r['path'] == path}
        pairs = [(index[3, i], index[4, i]) for i in range(trials if path == 'awgn' else 1)]
        for a, b in pairs:
            if (a['seed'] != b['seed'] or [v['view'] for v in a['views']] != [v['view'] for v in b['views']]
                    or a['packet_measured']['payload_complex_symbols'] != 48*count
                    or b['packet_measured']['payload_complex_symbols'] != 56*count):
                raise RuntimeError('pair must use identical cameras and trial seed, and send 48/56 symbols')
        metrics = {}
        for key in ('source_psnr', 'photo_psnr', 'source_ssim', 'photo_ssim', 'source_lpips', 'photo_lpips'):
            if key in pairs[0][0]:
                a, b = [fmean(p[side][key] for p in pairs) for side in (0, 1)]
                metrics[key] = dict(rate48=a, rate56=b, delta=b-a)
        item = dict(path=path, metrics=metrics,
                    paired_photo_psnr=[b['photo_psnr']-a['photo_psnr'] for a, b in pairs])
        for side, rate in ((0, 48), (1, 56)):
            records = [p[side] for p in pairs]
            item[f'channel_uses_{rate}'] = fmean(r['accounting']['total_channel_uses'] for r in records)
            if path == 'awgn':
                delivery = [r['actual_delivery'] for r in records]
                success = [r for r in delivery if r['status'] == 'success']
                item[f'actual_{rate}'] = dict(attempts=len(delivery), successes=len(success),
                    photo_psnr=fmean(r['metrics']['photo_psnr'] for r in success) if success else None)
        paired.append(item)
    return paired


def main(args):
    run, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('use a separate output directory')
    base, parent, settings, identity = load_endpoint(run)
    if 'clean_photo_supervision' not in parent:
        raise ValueError('expected the completed photo-anchored alternating endpoint')
    specs = parent['selected_scenes']
    training = [s for s in specs if s['role'] == 'train']
    if any(n <= 0 or n % len(training) for n in (args.bootstrap_steps, args.render_steps)):
        raise ValueError('each stage must give the training scenes equally many positive updates')
    settings.__dict__.update(parent['render_weights'])
    settings.grouped_attribute_supervision = False
    settings.record_symbol_diagnostics = False
    settings.local_response_weight = parent['local_response']['weight']
    scales = parent['attribute_supervision']['scales']
    device = device_for(args.device)
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    model = extend_codec(base)
    stage = model.layer_config.layer_count
    total = args.bootstrap_steps + args.render_steps
    bootstrap_lr, render_lr = 1e-4, 1e-5
    with (run/'checkpoints/final.pt').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    plan = json.loads(json.dumps(dict(version='progressive_rate_extension_v1',
        source_run=str(run), source_codec_id=identity, source_checkpoint_sha256=digest,
        channel=model.layer_config.to_dict(), semantic_slot=parent['semantic_slot'],
        selected_scenes=specs, scene_records=parent['scene_records'], evaluation=vars(settings),
        local_response=parent['local_response'], attribute_supervision=parent['attribute_supervision'],
        bootstrap_steps=args.bootstrap_steps, render_steps=args.render_steps,
        bootstrap_lr=bootstrap_lr, render_lr=render_lr, trainable_tier=stage,
        training_path='awgn', cost_unit='complex_channel_use_per_delivery')))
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
    # The source model shares the semantic module, and is only needed for a
    # numerical prefix check during setup.
    base.to(device)
    teacher, _ = load_semantic_slot(parent['semantic_slot']['checkpoint'])
    if state_digest(teacher.state_dict()) != parent['local_response']['teacher_state_sha256']:
        raise ValueError('archived local-response teacher differs from source run')
    teacher.to(device)
    latest = out/'checkpoints/latest.pt'
    saved = torch.load(latest, map_location='cpu', weights_only=True) if args.resume and latest.exists() else None
    progress = dict(step=0, cycles={}) if saved is None else saved['progress']
    step = progress['step']
    optimizer = configure_stage(model, stage, bootstrap_lr if step <= args.bootstrap_steps else render_lr)
    frozen = frozen_digest(model)
    if saved is not None:
        if saved['plan'] != plan or not 0 <= step <= total:
            raise ValueError('checkpoint does not match the rate extension')
        model.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optimizer'])
        if frozen_digest(model) != frozen or bool(model.neighbor_enabled):
            raise ValueError('frozen prefix changed')

    scenes, caches, cycles = {}, {}, {}
    if step < total:
        for spec in training:
            name = spec['name']
            scene = endpoint_scene(spec, parent, model, out, stream_images=True)
            for camera in scene.cameras:
                del camera.original_image
            scenes[name] = scene
            caches[name] = cache_scene(model, scene, local_response=True, response_teacher=teacher)
            check_prefix(base, model, scene, caches[name]['batches'], settings)
            for phase in ('bootstrap', 'render'):
                key = phase+'/'+name
                cycles[key] = RefinementViewCycle(scene.record['train_view_names'], settings.seed, name,
                                                 stage, progress['cycles'].get(key))
            print(f'{name}: cached {len(scene.raw)} Gaussians and verified the paired 48-symbol prefix', flush=True)
    del base, teacher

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
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = train_update(model, scene, caches[name], dict(stage=stage, phase=phase),
            visit+1, cameras, scales, settings, index, global_step=current)
        if not math.isfinite(float(loss)):
            raise RuntimeError('nonfinite extension loss')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        append_json(log, dict(step=current, phase=phase, scene=name, scene_visit=visit+1,
                             loss=float(loss), grad_norm=float(norm), **metrics))
        if current == 1 or current % (50 if phase == 'bootstrap' else 10) == 0:
            print(f'{phase} step={current}/{total} {name} loss={float(loss):.6g} '
                  f'latent_mse={metrics["latent_loss"]:.6g}', flush=True)
        if current % 100 == 0 or current in (args.bootstrap_steps, total):
            progress.update(step=current, cycles={key: cycle.state_dict() for key, cycle in cycles.items()})
            save(latest, model, optimizer, progress, plan, scales)
        if current == args.bootstrap_steps:
            save(out/'checkpoints/bootstrap_end.pt', model, optimizer, progress, plan, scales)

    if frozen_digest(model) != frozen:
        raise RuntimeError('a frozen model weight changed during extension training')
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
        rows = assess(model, scene, cached, settings, out/'evaluation'/scene.name,
                      scope='test', layers=(3, stage), perceptual=perceptual, actual=True)
        results[scene.name] = paired_results(rows, settings.trials, len(scene.raw))
        json_write(out/'paired_results.json', results)
        del scene, cached
    json_write(out/'complete.json', dict(status='complete', step=total, codec_id=model.identity()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--bootstrap-steps', type=int, default=8000)
    parser.add_argument('--render-steps', type=int, default=500)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
