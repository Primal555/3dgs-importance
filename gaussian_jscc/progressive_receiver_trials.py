"""Paired refinement trials around the private128 alternating codec."""
import argparse
import gc
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch

from .budgeted_allocation_kernel import rng_state, set_rng
from .cli import device_for, seed_all
from .modular_checkpoint import restore_rng
from .modular_experiment import json_write
from .optimization import preserved_rng
from .perceptual_metrics import LPIPSEvaluator
from .progressive_attribute_channel import LayeredAttributeCodec, configure_stage, frozen_digest, load_semantic_slot, state_digest
from .progressive_attribute_evaluation import assess, decode_cached, layout_for, render_metrics
from .progressive_attribute_experiment import save
from .progressive_attribute_joint import cache_frozen_inputs, update, validation_batches
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .progressive_photo_transfer import read, stage
from .progressive_q2_proxy import archived_updates, receiver_offsets
from .progressive_q3_finite_anchor import calibrate, clean_target, finite_update, monitor, q3_gradient
from .render_objective import image_distortion
from .render_validation import append_json


ARMS = ('q3_photo', 'q3_finite_anchor', 'q1_pointwise', 'q1_spatial')


def checkpoint(run, label):
    return torch.load(run/'checkpoints'/f'{label}.pt', map_location='cpu', weights_only=True)


def q1_model(base, mode, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        config = replace(base.layer_config, uniform_q1_receiver=mode)
        model = LayeredAttributeCodec(base.semantic, config)
    missing, extra = model.load_state_dict(base.state_dict(), strict=False)
    if extra or set(missing) != {'q1_receiver.'+k for k in model.q1_receiver.state_dict()}:
        raise ValueError('uniform q1 initialization changed the source model structure')
    return model.eval()


def trainable_parameters(model, tier, lr):
    if tier == 3:
        return configure_stage(model, tier, lr)
    model.requires_grad_(False)
    model.q1_receiver.requires_grad_(True)
    return torch.optim.Adam(model.q1_receiver.parameters(), lr=lr)


def prepare(run, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown trial {arm}')
    model, parent, final_step = stage(run, 'mixed')
    final = read(run/'complete.json')
    if final['step'] != final_step or final['codec_id'] != model.identity() or not parent.get('clean_photo_supervision'):
        raise ValueError('expected a completed clean-photo alternating endpoint')
    tier = 3 if arm.startswith('q3_') else 1
    phase = next(p for p in parent['alternating_schedule'] if p['name'] == f'q{tier}_pass_2')
    start_phase = next(p for p in parent['alternating_schedule'] if p['end_step'] == phase['start_step'])
    start = checkpoint(run, start_phase['name']+'_end')
    end = checkpoint(run, phase['name']+'_end')
    if start['plan'] != parent or end['plan'] != parent:
        raise ValueError('archived refinement plans differ')
    if start['progress']['step'] != phase['start_step'] or end['progress']['step'] != phase['end_step']:
        raise ValueError('archived refinement phase boundaries differ')
    settings = argparse.Namespace(**parent['evaluation'])
    if tier == 3:
        # Frozen mixed-only adaptation comes after q3. Uniform q3 must still be the archived control.
        if not model.layer_config.neighbor_mixed_only or any(
            not torch.equal(value, end['state'][key]) for key, value in model.state_dict().items()
            if key != 'neighbor_enabled' and not key.startswith('neighbor.')
        ):
            raise ValueError('final uniform q3 differs from its archived refinement endpoint')
        model.load_state_dict(start['state'])
        source_id = model.identity()
        source_stage, source_step = start_phase['name']+'_end', phase['start_step']
        lr = parent['lr']
        adam_state = start['progress']['paused_adam'][phase['lane']]
        description = 'q3 channel encoder and decoder'
    else:
        source_stage, source_step, source_id = 'final', final_step, final['codec_id']
        model = q1_model(model, arm.removeprefix('q1_'), settings.seed)
        lr, adam_state = 1e-4, None
        description = 'uniform q1 receiver correction only'
    trainable_parameters(model, tier, lr)
    specs = [s for s in parent['selected_scenes'] if s['role'] == 'train']
    history = archived_updates(run, phase, settings, specs, tier=tier)
    schedule = [(r['reference_update'], r['scene'], r['views']) for r in history]
    plan = dict(version='progressive_receiver_trials_v1', arm=arm, tier=tier, source_run=str(run),
                source_stage=source_stage, source_step=source_step, source_codec_id=source_id,
                control_codec_id=final['codec_id'], control_stage='final', channel=model.layer_config.to_dict(),
                training_phase=phase, total_updates=len(history), photo_rgb_weight=0.1 if arm == 'q3_photo' else 0.,
                trainable=description, lr=lr, frozen_sha256=frozen_digest(model),
                schedule_sha256=hashlib.sha256(json.dumps(schedule).encode()).hexdigest(),
                receiver_rng='archived '+phase['lane']+' stream', **{k: parent[k] for k in (
                    'semantic_slot', 'selected_scenes', 'scene_records', 'evaluation', 'render_weights',
                    'attribute_supervision', 'local_response', 'cost_protocol')})
    if tier == 1:
        plan['initial_receiver_sha256'] = state_digest(model.q1_receiver.state_dict())
        plan['trainable_parameters'] = sum(p.numel() for p in model.q1_receiver.parameters())
    if arm == 'q3_finite_anchor':
        if model.layer_config.q2_proxy_samples:
            raise ValueError('finite anchor requires the deterministic original sender')
        plan['finite_anchor'] = dict(target='frozen start semantic decoder RGB with delivered XYZ',
            objective='mean per-camera RGB MSE on the finite-noiseless q3 received packet',
            codeword='same deterministic transmission as original AWGN update, no optimizer step between branches',
            gradient_norm_ratio=0.25, calibration_windows=4, monitor_step=125)
    return (model, adam_state, parent, json.loads(json.dumps(plan)), history, start['progress']['noise_states'][phase['lane']],
            end['rng'])


def paired_results(rows, archive, plan, name, names):
    """Keep delivered quality, the reliable-side comparison and billed attempts distinguishable."""
    tier = plan['tier']
    new = {(r['path'], r['trial']): r for r in rows if r['layer'] == tier}
    old = {(r['path'], r['trial']): r for r in archive['rows'] if r['layer'] == tier}
    expected = {('finite_noiseless', 0)} | {('awgn', i) for i in range(plan['evaluation']['trials'])}
    if new.keys() != expected or old.keys() != expected:
        raise ValueError('incomplete paired test')
    matched = {}
    for path in ('finite_noiseless', 'awgn'):
        pairs = [(old[k], new[k]) for k in sorted(expected) if k[0] == path]
        for a, b in pairs:
            if a['codec_id'] != plan['control_codec_id'] or (a['seed'], a['snr_db']) != (b['seed'], b['snr_db']):
                raise ValueError('test control identity or noise mismatch')
            for row in (a, b):
                if row['scene'] != name or row['scope'] != 'test' or [v['view'] for v in row['views']] != names:
                    raise ValueError('test scene or cameras differ')
        item = {}
        for metric in ('photo_psnr', 'photo_mse', 'source_psnr', 'source_mse'):
            a, b = [fmean(pair[i][metric] for pair in pairs) for i in (0, 1)]
            item[metric] = dict(control=a, trial=b, change=b-a)
        item['channel_uses_per_attempt'] = [[r['accounting']['total_channel_uses'] for r in pair] for pair in pairs]
        if path == 'awgn':
            delivered = [[r['actual_delivery'] for r in pair] for pair in pairs]
            successful = [pair for pair in delivered if all(link['status'] == 'success' for link in pair)]
            item['attempts'] = len(pairs)
            item['control_successes'], item['trial_successes'] = [
                sum(pair[i]['status'] == 'success' for pair in delivered) for i in (0, 1)]
            item['paired_delivered_photo_changes_db'] = [
                b['metrics']['photo_psnr']-a['metrics']['photo_psnr'] for a, b in successful]
        matched[path] = item
    matched['noise_gap_change_db'] = matched['finite_noiseless']['photo_psnr']['change']-matched['awgn']['photo_psnr']['change']
    return matched


@torch.no_grad()
def evaluate(run, out, model, parent, plan, settings, device):
    model.eval().requires_grad_(False)
    perceptual = LPIPSEvaluator(device) if settings.lpips else None
    paired_clean = 'finite_anchor' in plan
    control = None
    if paired_clean:
        control, _, _, _ = load_endpoint(run)
        control.to(device).eval().requires_grad_(False)
    for spec in parent['selected_scenes']:
        name = spec['name']
        scene = endpoint_scene(spec, parent, model, out, stream_images=paired_clean)
        archive = read(run/'evaluation/final'/name/'summary.json')
        # Both semantic endpoints are frozen, so their archived clean render is reusable.
        scene._progressive_clean_metrics = {'test': archive['clean']}
        cached = validation_batches(model, scene, cache_frozen_inputs(model, scene, None))
        rows = assess(model, scene, cached, settings, out/'evaluation/test'/name, scope='test',
                      layers=(plan['tier'],), actual=True, perceptual=perceptual, paired_reconstruction=paired_clean)
        result = paired_results(rows, archive, plan, name, scene.record['test_view_names'])
        if paired_clean:
            layout = layout_for(scene, 3, settings.seed, layers=3)
            seed = settings.seed+1000
            clean, _ = decode_cached(control, scene, cached, layout, settings.snr, seed, clean=True)
            finite, _ = decode_cached(control, scene, cached, layout, settings.snr, seed, noiseless=True)
            check = render_metrics(finite, control, scene, scene.test_cameras, None,
                                   extra_references={'versus_clean': clean})
            previous = next(r for r in archive['rows'] if r['layer'] == 3 and r['path'] == 'finite_noiseless')
            if any(abs(check[key]-previous[key]) > 1e-3 for key in ('photo_psnr', 'source_psnr')):
                raise ValueError('finite control does not reproduce the archived renders')
            control_mse = check['versus_clean_mse']
            trial_mse = next(r['versus_clean_mse'] for r in rows if r['path'] == 'finite_noiseless')
            result['finite_noiseless']['versus_clean_rgb_mse'] = dict(
                control=control_mse, trial=trial_mse, change=trial_mse-control_mse)
            del clean, finite
        psnrs = []
        for camera in scene.test_cameras:
            mse = image_distortion(scene.reference.get(camera, device), camera.original_image[:3].to(device))
            psnrs.append(float(-10*mse.clamp_min(1e-12).log10()))
        result.update(original_scene_photo_psnr=fmean(psnrs), pure_semantic_photo_psnr=archive['clean']['photo_psnr'])
        json_write(out/'evaluation/test'/name/'paired.json', result)
        del cached, scene, rows
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def train(out, model, adam_state, parent, plan, history, initial_noise, end_rng, settings, device, resume,
          through_step, yield_on):
    model.to(device)
    optimizer = trainable_parameters(model, plan['tier'], plan['lr'])
    if adam_state is not None:
        optimizer.load_state_dict(adam_state)
    latest = out/'checkpoints/latest.pt'
    saved = checkpoint(out, 'latest') if resume and latest.is_file() else None
    step = 0
    if saved is not None:
        if saved['plan'] != plan:
            raise ValueError('checkpoint belongs to a different experiment')
        model.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optimizer'])
        step = saved['progress']['step']
    if not 0 <= step <= len(history) or frozen_digest(model) != plan['frozen_sha256']:
        raise ValueError('invalid step or frozen model state')
    teacher, _ = load_semantic_slot(parent['semantic_slot']['checkpoint'])
    if state_digest(teacher.state_dict()) != plan['local_response']['teacher_state_sha256']:
        raise ValueError('local response teacher differs from the control')
    teacher.to(device)
    train_scenes, inputs, cameras = {}, {}, {}
    anchor = plan.get('finite_anchor')
    targets = {}
    for spec in parent['selected_scenes']:
        if spec['role'] == 'train':
            scene = endpoint_scene(spec, parent, model, out, stream_images=bool(anchor))
            train_scenes[scene.name] = scene
            cameras[scene.name] = {str(c.image_name): c for c in scene.cameras}
            inputs[scene.name] = cache_frozen_inputs(model, scene, teacher)
            if anchor:
                # Both training targets come from PLY/clean renders. Photo metrics
                # only need the separately loaded validation and test images.
                for camera in scene.cameras:
                    del camera.original_image
                targets[scene.name] = clean_target(model, scene, settings, inputs[scene.name])
                print(f'{scene.name}: cached the frozen clean reconstruction', flush=True)
    log = out/'metrics/loss.jsonl'
    log.parent.mkdir(exist_ok=True)
    if resume:
        lines = log.read_bytes().splitlines(keepends=True) if log.is_file() else []
        if len(lines) < step:
            raise ValueError('training log ends before the checkpoint')
        tmp = log.with_suffix('.tmp')
        tmp.write_bytes(b''.join(lines[:step]))
        tmp.replace(log)
    expected = end_rng['torch']
    offsets = None
    if device.type == 'cuda':
        index = torch.cuda.current_device() if device.index is None else device.index
        expected = end_rng['cuda'][index]
        offsets = receiver_offsets(device, initial_noise, expected, train_scenes, history)
    if saved is None:
        set_rng(initial_noise, device)
    else:
        restore_rng(saved['rng'])
    del saved

    def window(row):
        return [cameras[row['scene']][key] for key in row['views']]

    def awgn(row):
        name, reference = row['scene'], row['reference_update']
        model.train()
        if plan['tier'] == 1:
            model.neighbor.eval()
        return update(model, train_scenes[name], plan['tier'], (reference-1)//len(train_scenes)+1,
            window(row), settings, supervision=plan['attribute_supervision'], teacher=teacher,
            render_weights=plan['render_weights'], response_weight=plan['local_response']['weight'],
            response_seed=settings.seed+900001*reference, frozen_inputs=inputs[name], photo_rgb_weight=plan['photo_rgb_weight'])

    def finite(row, weight):
        name = row['scene']
        return finite_update(model, train_scenes[name], window(row), settings, inputs[name], targets[name], weight)

    weight = 0.
    if anchor:
        calibration_path = out/'finite_anchor_calibration.json'
        if calibration_path.exists():
            calibration = read(calibration_path)
            if calibration['schedule_sha256'] != plan['schedule_sha256']:
                raise ValueError('calibration belongs to a different training schedule')
        else:
            if step:
                raise ValueError('resuming a finite anchor requires its original calibration')
            calibration = calibrate(model, optimizer, device, history[:anchor['calibration_windows']],
                                    awgn, finite, anchor['gradient_norm_ratio'])
            calibration['schedule_sha256'] = plan['schedule_sha256']
            json_write(calibration_path, calibration)
        weight = calibration['weight']
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError('finite anchor requires a positive calibrated weight')
        print(f'finite anchor fixed RGB coefficient {weight:.6g}', flush=True)

    def midpoint():
        marker = out/'evaluation'/f'monitor_{anchor["monitor_step"]:06d}'/'summary.json'
        if marker.exists():
            return
        with preserved_rng(device):
            report = {}
            for name, scene in train_scenes.items():
                cache = validation_batches(model, scene, inputs[name])
                archive = read(Path(plan['source_run'])/'evaluation/q3_pass_2_end'/name/'summary.json')
                report[name] = monitor(model, scene, cache, settings, targets[name], archive)
        json_write(marker, report)
        print('finite anchor midpoint validation completed', flush=True)

    if anchor and step == anchor['monitor_step']:
        midpoint()
    stop = len(history) if through_step is None else min(through_step, len(history))
    for i in range(step, stop):
        started = time.monotonic()
        row = history[i]
        name, reference = row['scene'], row['reference_update']
        if offsets is not None and torch.cuda.default_generators[index].get_offset() != offsets[i]:
            raise RuntimeError(f'receiver noise differs at update {i+1}')
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = awgn(row)
        if anchor:
            audit_gradient = i == 0 or (i+1) % 25 == 0
            noisy = q3_gradient(model) if audit_gradient else None
            added, mse = finite(row, weight)
            metrics.update(awgn_loss=loss, finite_anchor_rgb_mse=mse, weighted_finite_anchor_loss=added)
            if noisy is not None:
                contribution = q3_gradient(model)-noisy
                metrics['finite_to_awgn_gradient_ratio'] = float(contribution.norm()/noisy.norm().clamp_min(1e-12))
            loss += added
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        secs = time.monotonic()-started
        append_json(log, dict(step=i+1, scene=name, reference_update=reference, views=row['views'],
                              loss=loss, grad_norm=float(norm), seconds=secs, **metrics))
        yielding = yield_on is not None and yield_on.exists() and i+1 < len(history)
        if i == 0 or (i+1) % 10 == 0:
            print(f"{plan['arm']} {i+1}/{len(history)} {name} loss={loss:.7g} sec={secs:.1f}", flush=True)
        if yielding or i == 0 or (i+1) % 25 == 0 or i+1 == stop:
            if frozen_digest(model) != plan['frozen_sha256']:
                raise RuntimeError('frozen model weights changed')
            save(latest, model, optimizer, dict(step=i+1), plan, plan['attribute_supervision']['scales'])
        if anchor and i+1 == anchor['monitor_step']:
            midpoint()
        if yielding:
            print(f"Yielding GPU at update {i+1} for {yield_on}", flush=True)
            return
    if max(step, stop) < len(history):
        return
    if not torch.equal(rng_state(device), expected):
        raise RuntimeError('final receiver noise state differs from the matched control')
    save(out/'checkpoints/final.pt', model, optimizer, dict(step=len(history)), plan, plan['attribute_supervision']['scales'])
    json_write(out/'training_verified.json', dict(step=len(history), receiver_rng_matches_archive=True,
               frozen_sha256=plan['frozen_sha256'], schedule_sha256=plan['schedule_sha256']))


def main(run, out, arm, *, resume=False, device_name='cuda', through_step=None, train_only=False, yield_on=None):
    run, out = run.resolve(), out.resolve()
    if run.is_relative_to(out) or out.is_relative_to(run):
        raise ValueError('experiment and source directories must be separate')
    if through_step is not None and through_step < 1:
        raise ValueError('checkpoint boundary must be positive')
    if yield_on is not None and yield_on.exists():
        return
    model, adam_state, parent, plan, history, initial_noise, end_rng = prepare(run, arm)
    if resume:
        if read(out/'plan.json') != plan:
            raise ValueError('resume plan mismatch')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', plan)
    device = device_for(device_name)
    settings = argparse.Namespace(**plan['evaluation'])
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    if not (out/'training_verified.json').exists():
        train(out, model, adam_state, parent, plan, history, initial_noise, end_rng, settings, device, resume,
              through_step, yield_on)
        if not (out/'training_verified.json').exists():
            return
    else:
        saved = checkpoint(out, 'final')
        if saved['plan'] != plan or saved['progress']['step'] != len(history):
            raise ValueError('completed training checkpoint does not match the plan')
        model.load_state_dict(saved['state'])
        del saved
    if train_only:
        return
    del adam_state
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    evaluate(run, out, model.to(device), parent, plan, settings, device)
    json_write(out/'complete.json', dict(status='complete', arm=arm, step=len(history), codec_id=model.identity()))


def compare_receivers(pointwise, spatial):
    plans = [read(run/'plan.json') for run in (pointwise, spatial)]
    if [p['arm'] for p in plans] != ['q1_pointwise', 'q1_spatial']:
        raise ValueError('expected pointwise and spatial q1 runs')
    for key in ('source_codec_id', 'source_step', 'frozen_sha256', 'initial_receiver_sha256',
                'trainable_parameters', 'training_phase', 'schedule_sha256', 'lr', 'evaluation'):
        if plans[0][key] != plans[1][key]:
            raise ValueError('unmatched q1 comparison: '+key)
    identities = [read(run/'complete.json')['codec_id'] for run in (pointwise, spatial)]
    results = {}
    for spec in plans[0]['selected_scenes']:
        name = spec['name']
        a, b = [read(run/'evaluation/test'/name/'summary.json') for run in (pointwise, spatial)]
        if any(r['codec_id'] != identities[1] for r in b['rows']):
            raise ValueError('spatial rows do not belong to the completed model')
        results[name] = paired_results(b['rows'], a, dict(plans[1], control_codec_id=identities[0]),
                                       name, plans[0]['scene_records'][name]['test_view_names'])
    json_write(spatial/'paired_self_vs_spatial.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--pointwise-control', type=Path)
    parser.add_argument('--through-step', type=int, help='save and yield the GPU at this optimizer step')
    parser.add_argument('--train-only', action='store_true', help='defer final digital delivery to a resumed run')
    parser.add_argument('--yield-on', type=Path, help='checkpoint and release the GPU when this file appears')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.pointwise_control and args.arm != 'q1_spatial':
        parser.error('--pointwise-control belongs to q1_spatial')
    main(args.run, args.out, args.arm, resume=args.resume, through_step=args.through_step,
         train_only=args.train_only, yield_on=args.yield_on)
    if args.pointwise_control and (args.out/'complete.json').exists():
        compare_receivers(args.pointwise_control, args.out)
