"""Replay the archived second q2 refinement with a transmitter-local Monte Carlo estimate."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import fmean

import torch

from .budgeted_allocation_kernel import rng_state, set_rng
from .cli import device_for, seed_all
from .modular_checkpoint import restore_rng
from .modular_experiment import json_write
from .progressive_attribute_channel import (EIGHT_RATES, Q2_PROXY_SEED, configure_stage, frozen_digest,
                                            load_semantic_slot, state_digest)
from .progressive_attribute_evaluation import assess
from .progressive_attribute_experiment import save
from .progressive_attribute_joint import cache_frozen_inputs, update, validation_batches
from .progressive_attribute_snr_check import endpoint_scene
from .progressive_photo_transfer import stage
from .render_validation import append_json


START = 'q1_pass_2_end'
CONTROL = 'q2_pass_2'


def archived_updates(run, phase, settings, train_specs, *, tier=2):
    rows = []
    with (run/'metrics/loss.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['step'] <= phase['start_step']:
                continue
            i = len(rows)
            if (row['step'] != phase['start_step'] + i + 1 or row['phase'] != phase['name'] or
                    row['reference_update'] != phase['reference_step'] + i + 1 or
                    row['scene'] != train_specs[i % len(train_specs)]['name'] or
                    (row['layout'], row['path']) != (tier, 'awgn') or
                    len(set(row['views'])) != settings.views_per_step or len(row['views']) != settings.views_per_step):
                raise ValueError('archived refinement update, camera window or noise schedule mismatch')
            rows.append(row)
            if row['step'] == phase['end_step']:
                break
    if len(rows) != phase['end_step'] - phase['start_step']:
        raise ValueError('incomplete archived refinement phase')
    return rows


@torch.no_grad()
def cache_proxies(model, scene, frozen_inputs, snr):
    """q1 weights, the full retained set, scene blocks and SNR stay fixed throughout this run."""
    if (len(frozen_inputs) != len(scene.group_ids) or
            any(p.requires_grad for module in (model.encoders[0], model.decoders[0]) for p in module.parameters())):
        raise ValueError('q2 proxy caching requires matched blocks and a frozen q1')
    device = next(model.parameters()).device
    proxies, first, shift_sum, count = [], 0, 0., 0
    for (latent, _), ids in zip(frozen_inputs, scene.group_ids):
        y, active = latent.to(device), (ids >= 0).to(device)
        z, scales = model.encode(y, active.long(), snr)
        estimate = model.mean_q1_recovery(z, scales, active, snr, first)
        clean = model.advance(1, z, scales, torch.zeros_like(y), active, snr)
        diff = (estimate-clean)[active]
        shift_sum += float(diff.square().sum())
        count += diff.numel()
        proxies.append(estimate.cpu())
        first += len(ids)
    return proxies, dict(blocks=first, gaussian_count=count//model.cfg.latent_dim,
                         mean_square_shift_from_clean_q1=shift_sum/count)


def receiver_offsets(device, initial, final, train, history):
    """Reconstruct the archived CUDA noise positions using one isolated draw per batch shape."""
    generator = torch.Generator(device=device)
    generator.set_state(initial)
    first = generator.get_offset()
    strides = {}
    for name, scene in train.items():
        before = generator.get_offset()
        for f in scene.groups:
            torch.randn(*f.shape[:-1], EIGHT_RATES[-1], 2, dtype=f.dtype, device=device, generator=generator)
        strides[name] = generator.get_offset() - before
    offsets = [first]
    for row in history:
        stride = 0 if row.get('path') == 'finite_noiseless' else strides[row['scene']]
        offsets.append(offsets[-1] + stride)
    generator.set_offset(offsets[-1])
    if not torch.equal(generator.get_state(), final):
        raise ValueError('archived endpoint does not match the paired batch shape and receiver noise schedule')
    return offsets


def compare(rows, archived, control_id, scene, settings):
    keys = [('finite_noiseless', 0)] + [('awgn', i) for i in range(settings.trials)]
    def index(records, identity):
        chosen = {(r['path'], r['trial']): r for r in records if r['layer'] == 2}
        if chosen.keys() != set(keys):
            raise ValueError('incomplete q2 paired evaluation')
        for (path, trial), r in chosen.items():
            if (r['codec_id'] != identity or r['scene'] != scene.name or r['scope'] != 'validation' or
                    r['snr_db'] != settings.snr or r.get('condition_snr_db', settings.snr) != settings.snr or
                    r['seed'] != settings.seed+1000+trial or
                    [v['view'] for v in r['views']] != scene.record['validation_view_names']):
                raise ValueError('q2 validation identity, noise or cameras differ')
        return chosen
    base, new = index(archived, control_id), index(rows, rows[0]['codec_id'])
    result = {}
    for path in ('finite_noiseless', 'awgn'):
        selected = [k for k in keys if k[0] == path]
        item = {}
        for metric in ('photo_psnr', 'photo_mse', 'source_psnr', 'source_mse'):
            a, b = [fmean(group[k][metric] for k in selected) for group in (base, new)]
            item[metric] = dict(clean_proxy=a, noise_proxy=b, change=b-a)
        item['paired_photo_changes_db'] = [new[k]['photo_psnr']-base[k]['photo_psnr'] for k in selected]
        a, b = [group[selected[0]]['accounting']['total_channel_uses'] for group in (base, new)]
        item['total_channel_uses'] = dict(clean_proxy=a, noise_proxy=b, change=b-a)
        result[path] = item
    return result


def main(run, out, *, samples=10, device_name='cuda', resume=False):
    run, out = run.resolve(), out.resolve()
    if samples < 1 or out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('positive sample count and an independent output directory required')
    start = torch.load(run/'checkpoints'/f'{START}.pt', map_location='cpu', weights_only=True)
    model, parent, end_step = stage(run, CONTROL)
    control_id = model.identity()
    phase = next(p for p in parent['alternating_schedule'] if p['name'] == CONTROL)
    if (start['plan'] != parent or start['family'] != parent['version'] or
            start['progress']['step'] != phase['start_step'] or end_step != phase['end_step'] or
            phase['lane'] != 'q2' or parent['evaluation']['snr'] != 10 or model.layer_config.q2_proxy_samples):
        raise ValueError('expected consecutive clean-proxy alternating checkpoints at the archived q2 phase')
    configure_stage(model, 2, parent['lr'])
    frozen = frozen_digest(model)
    model.load_state_dict(start['state'])
    if frozen_digest(model) != frozen:
        raise ValueError('archived q2 refinement changed frozen model weights')
    source_id = model.identity()
    model.layer_config = replace(model.layer_config, q2_proxy_samples=samples)
    settings = argparse.Namespace(**parent['evaluation'])
    specs = [s for s in parent['selected_scenes'] if s['role'] == 'train']
    history = archived_updates(run, phase, settings, specs)
    schedule_hash = hashlib.sha256(json.dumps([(r['reference_update'], r['scene'], r['views'])
                                                for r in history]).encode()).hexdigest()
    plan = dict(version='progressive_q2_noise_proxy_v1', source_run=str(run), source_stage=START,
                source_step=phase['start_step'], source_codec_id=source_id, control_stage=CONTROL+'_end',
                control_codec_id=control_id, total_updates=len(history), schedule_sha256=schedule_hash,
                sender_proxy_samples=samples, sender_proxy_base_seed=Q2_PROXY_SEED,
                receiver_rng='archived q2 stream', trainable='q2 encoder and decoder only',
                frozen_sha256=frozen, channel=model.layer_config.to_dict(),
                **{k: parent[k] for k in ('semantic_slot', 'selected_scenes', 'scene_records', 'evaluation',
                                          'lr', 'render_weights', 'attribute_supervision', 'local_response', 'cost_protocol')})
    plan = json.loads(json.dumps(plan))
    if resume:
        if json.loads((out/'plan.json').read_bytes()) != plan:
            raise ValueError('resume plan mismatch')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', plan)

    device = device_for(device_name)
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    model.to(device)
    optimizer = configure_stage(model, 2, plan['lr'])
    optimizer.load_state_dict(start['progress']['paused_adam']['q2'])
    latest = out/'checkpoints/latest.pt'
    saved = torch.load(latest, map_location='cpu', weights_only=True) if resume and latest.exists() else None
    progress = dict(step=0) if saved is None else saved['progress']
    if saved is not None:
        if saved['plan'] != plan:
            raise ValueError('checkpoint plan mismatch')
        model.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optimizer'])
        if not 0 <= progress['step'] <= len(history) or frozen_digest(model) != frozen:
            raise ValueError('invalid q2 resume step or frozen state')
    teacher, _ = load_semantic_slot(parent['semantic_slot']['checkpoint'])
    if state_digest(teacher.state_dict()) != parent['local_response']['teacher_state_sha256']:
        raise ValueError('frozen local response teacher differs from archive')
    teacher.to(device)
    train, inputs, proxies, cameras, diagnostics = {}, {}, {}, {}, {}
    for spec in specs:
        scene = endpoint_scene(spec, parent, model, out)
        name = scene.name
        train[name] = scene
        cameras[name] = {str(c.image_name): c for c in scene.cameras}
        inputs[name] = cache_frozen_inputs(model, scene, teacher)
        proxies[name], diagnostics[name] = cache_proxies(model, scene, inputs[name], settings.snr)
        print(f'{name} cached q1 estimates: {diagnostics[name]}', flush=True)
    json_write(out/'proxy_diagnostics.json', diagnostics)
    log = out/'metrics/loss.jsonl'
    log.parent.mkdir(exist_ok=True)
    if resume:
        lines = log.read_bytes().splitlines(keepends=True) if log.exists() else []
        if len(lines) < progress['step']:
            raise ValueError('missing q2 training records before checkpoint')
        tmp = log.with_suffix('.tmp')
        tmp.write_bytes(b''.join(lines[:progress['step']]))
        tmp.replace(log)
    initial_rng = start['progress']['noise_states']['q2']
    control = torch.load(run/'checkpoints'/f'{CONTROL}_end.pt', map_location='cpu', weights_only=True)
    device_index = device.index
    expected_rng = control['rng']['torch']
    if device.type == 'cuda':
        device_index = torch.cuda.current_device() if device_index is None else device_index
        expected_rng = control['rng']['cuda'][device_index]
    del control
    offsets = receiver_offsets(device, initial_rng, expected_rng, train, history) if device.type == 'cuda' else None
    if saved is None:
        restore_rng(start['rng'])
        set_rng(initial_rng, device)
    else:
        restore_rng(saved['rng'])
    del saved, start
    scales = plan['attribute_supervision']['scales']
    print(f"q2 noise proxy: {progress['step']}/{len(history)}, historical control {phase['start_step']}..{end_step}", flush=True)
    for i in range(progress['step'], len(history)):
        row = history[i]
        name, reference = row['scene'], row['reference_update']
        window = [cameras[name][key] for key in row['views']]
        if offsets is not None and torch.cuda.default_generators[device_index].get_offset() != offsets[i]:
            raise RuntimeError(f'receiver noise position differs at archived step {row["step"]}')
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = update(model, train[name], 2, (reference-1)//len(train)+1, window, settings,
            supervision=plan['attribute_supervision'], teacher=teacher, render_weights=plan['render_weights'],
            response_weight=plan['local_response']['weight'], response_seed=settings.seed+900001*reference,
            frozen_inputs=inputs[name], q2_proxies=proxies[name])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        progress['step'] = i+1
        append_json(log, dict(step=i+1, archive_step=row['step'], scene=name, views=row['views'],
                              reference_update=reference, loss=loss, archived_loss=row['loss'],
                              grad_norm=float(norm), **metrics))
        if i == 0 or (i+1) % 10 == 0:
            print(f'q2 {i+1}/{len(history)} {name} loss={loss:.7g}', flush=True)
        if i == 0 or (i+1) % 25 == 0 or i+1 == len(history):
            if frozen_digest(model) != frozen:
                raise RuntimeError('frozen q1, semantics or higher layers changed')
            save(latest, model, optimizer, progress, plan, scales)

    if not torch.equal(rng_state(device), expected_rng):
        raise RuntimeError('receiver noise stream differs from the archived q2 endpoint')
    save(out/'checkpoints/final.pt', model, optimizer, progress, plan, scales)
    json_write(out/'training_verified.json', dict(step=len(history), frozen_sha256=frozen,
                                                  receiver_rng_matches_archive=True, schedule_sha256=schedule_hash))
    results = {}
    for spec in parent['selected_scenes']:
        name = spec['name']
        if name in train:
            scene = train[name]
            cached = validation_batches(model, scene, inputs[name])
            scope = 'validation'
        else:
            scene = endpoint_scene(spec, parent, model, out)
            heldout = cache_frozen_inputs(model, scene, None)
            proxies[name], _ = cache_proxies(model, scene, heldout, settings.snr)
            cached = validation_batches(model, scene, heldout)
            scope = 'test'
        rows = assess(model, scene, cached, settings, out/'evaluation'/scope/name, scope=scope, layers=(2,),
                      actual=True, q2_proxies=proxies[name])
        if name in train:
            archive = json.loads((run/'evaluation'/(CONTROL+'_end')/name/'summary.json').read_bytes())
            results[name] = compare(rows, archive['rows'], control_id, scene, settings)
            json_write(out/'paired_validation.json', results)
    json_write(out/'complete.json', dict(status='complete', step=progress['step'], codec_id=model.identity()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    main(args.run, args.out, samples=args.samples, resume=args.resume)
