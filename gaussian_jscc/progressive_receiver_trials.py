"""Paired refinement trials around the private128 alternating codec."""
import argparse
import gc
import hashlib
import json
import math
import time
from copy import deepcopy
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
from .progressive_q3_receiver_anchor import calibrate as calibrate_noisy, receiver_adam_state, set_ratio
from .render_objective import image_distortion
from .rendering import RenderReference
from .render_validation import append_json


MATURE_ARM = 'q3_rx_mature_codeword25'
ALTERNATING_Q3 = 'q3_alternating_finite_awgn'
DEEP_Q3 = 'q3_alternating_finite_awgn_deep'
CODEWORD_ARMS = {'q3_rx_codeword25': .25, 'q3_rx_codeword50': .50, MATURE_ARM: .25}
Q3_RECEIVER_ARMS = ('q3_rx_control', 'q3_rx_noisy_anchor', *CODEWORD_ARMS)
ARMS = ('q3_photo', 'q3_finite_anchor', ALTERNATING_Q3, DEEP_Q3, 'q1_pointwise', 'q1_spatial', *Q3_RECEIVER_ARMS)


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


def deepen_q3(base, adam_state, seed, lr):
    """Keep the original receive function and carry Adam moments by parameter name."""
    config = replace(base.layer_config, q3_decoder_extra_hidden=64)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = LayeredAttributeCodec(base.semantic, config)
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    added = {'decoders.2.extra_block.' + k for k in model.decoders[2].extra_block.state_dict()}
    if set(missing) != added or unexpected:
        raise ValueError('q3 depth trial requires the original shallow decoder')
    names = []
    for codec in (base, model):
        configure_stage(codec, 3, lr)
        names.append([n for n, p in codec.named_parameters() if p.requires_grad])
    old_names, new_names = names
    group, = adam_state['param_groups']
    if set(new_names) != set(old_names) | added:
        raise ValueError('q3 depth trial changed the original trainable parameters')
    new_ids = {name: i for i, name in enumerate(new_names)}
    by_id = dict(zip(group['params'], old_names, strict=True))
    state = {new_ids[by_id[i]]: slot for i, slot in adam_state['state'].items()}
    return model, dict(state=state, param_groups=[dict(group, params=list(range(len(new_names))))])


def trainable_parameters(model, tier, lr, *, receiver_only=False):
    if tier == 3:
        optimizer = configure_stage(model, tier, lr)
        if receiver_only:
            model.encoders[2].requires_grad_(False)
            return torch.optim.Adam(model.decoders[2].parameters(), lr=lr)
        return optimizer
    model.requires_grad_(False)
    model.q1_receiver.requires_grad_(True)
    return torch.optim.Adam(model.q1_receiver.parameters(), lr=lr)


def prepare(run, arm, mature_teacher_run=None):
    if arm not in ARMS:
        raise ValueError(f'unknown trial {arm}')
    if (arm == MATURE_ARM) != (mature_teacher_run is not None):
        raise ValueError('only the mature-codeword trial takes a completed teacher run')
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
        if arm == DEEP_Q3:
            model, adam_state = deepen_q3(model, adam_state, settings.seed, lr)
    else:
        source_stage, source_step, source_id = 'final', final_step, final['codec_id']
        model = q1_model(model, arm.removeprefix('q1_'), settings.seed)
        lr, adam_state = 1e-4, None
        description = 'uniform q1 receiver correction only'
    receiver_only = arm in Q3_RECEIVER_ARMS
    if receiver_only:
        adam_state = receiver_adam_state(adam_state, model)
        description = 'q3 channel decoder only'
    trainable_parameters(model, tier, lr, receiver_only=receiver_only)
    specs = [s for s in parent['selected_scenes'] if s['role'] == 'train']
    history = archived_updates(run, phase, settings, specs, tier=tier)
    schedule = [(r['reference_update'], r['scene'], r['views']) for r in history]
    if arm in (ALTERNATING_Q3, DEEP_Q3):
        history = [dict(row, path=path) for row in history for path in ('awgn', 'finite_noiseless')]
        schedule = [(r['reference_update'], r['scene'], r['views'], r['path']) for r in history]
    plan = dict(version='progressive_receiver_trials_v1', arm=arm, tier=tier, source_run=str(run),
                source_stage=source_stage, source_step=source_step, source_codec_id=source_id,
                control_codec_id=final['codec_id'], control_stage='final', channel=model.layer_config.to_dict(),
                training_phase=phase, total_updates=len(history), photo_rgb_weight=0.1 if arm == 'q3_photo' else 0.,
                trainable=description, lr=lr, frozen_sha256=frozen_digest(model),
                schedule_sha256=hashlib.sha256(json.dumps(schedule).encode()).hexdigest(),
                receiver_rng='archived '+phase['lane']+' stream', **{k: parent[k] for k in (
                    'semantic_slot', 'selected_scenes', 'scene_records', 'evaluation', 'render_weights',
                    'attribute_supervision', 'local_response', 'cost_protocol')})
    if arm in (ALTERNATING_Q3, DEEP_Q3):
        plan['alternating_paths'] = dict(order=['awgn', 'finite_noiseless'], updates_per_path=len(history)//2,
                                        monitor_step=len(history)//2, windows='same archived cameras per pair')
        # Replay the q3 refinement objective for both paths. The semantic endpoints are frozen.
        plan['attribute_supervision'] = dict(plan['attribute_supervision'], semantic_anchor_weight=0.)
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
    if receiver_only:
        if model.layer_config.q2_proxy_samples:
            raise ValueError('receiver pair requires the original deterministic sender')
        plan['receiver_only'] = dict(adam='inherited q3 decoder moments', monitor_step=125)
        if arm != 'q3_rx_control':
            plan['noisy_anchor'] = dict(target='frozen start semantic decoder RGB with delivered XYZ',
                objective='mean per-camera RGB MSE on the existing AWGN reconstruction',
                gradient_norm_ratio=0.25, calibration_windows=4)
            if arm in CODEWORD_ARMS:
                plan['noisy_anchor'].update(target='frozen start q3 finite-noiseless render of the same codeword',
                                            gradient_norm_ratio=CODEWORD_ARMS[arm])
            if arm == MATURE_ARM:
                root = mature_teacher_run.resolve()
                archived = read(root/'plan.json')
                expected = dict(plan, arm='q3_rx_control')
                expected.pop('noisy_anchor')
                complete = read(root/'complete.json')
                if (archived != json.loads(json.dumps(expected)) or complete.get('status') != 'complete'
                        or complete['arm'] != 'q3_rx_control' or complete['step'] != len(history)):
                    raise ValueError('mature teacher must be the completed matched receiver-only control')
                plan['noisy_anchor'].update(target='matched final q3 receiver finite-noiseless RGB of the same codeword',
                                            teacher_run=str(root), teacher_codec_id=complete['codec_id'])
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
    finite_trial = 'finite_anchor' in plan
    paired_clean = finite_trial or 'receiver_only' in plan or 'alternating_paths' in plan
    control = None
    if finite_trial:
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
        if finite_trial:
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
          through_step, yield_on, calibration_from=None):
    model.to(device)
    receiver_only = plan.get('receiver_only')
    optimizer = trainable_parameters(model, plan['tier'], plan['lr'], receiver_only=bool(receiver_only))
    if adam_state is not None:
        optimizer.load_state_dict(adam_state)
    latest = out/'checkpoints/latest.pt'
    saved = checkpoint(out, 'latest') if resume and latest.is_file() else None
    codeword = plan['arm'] in CODEWORD_ARMS
    target_model = deepcopy(model).requires_grad_(False).eval() if codeword else None
    start_teacher = None
    if plan['arm'] == MATURE_ARM:
        start_teacher = target_model
        spec = plan['noisy_anchor']
        state = checkpoint(Path(spec['teacher_run']), 'final')
        target_model = deepcopy(start_teacher)
        if (state['progress']['step'] != len(history) or state['plan'] != read(Path(spec['teacher_run'])/'plan.json')
                or any(not torch.equal(v.cpu(), state['state'][k]) for k,v in start_teacher.state_dict().items()
                       if not k.startswith('decoders.2.'))):
            raise ValueError('mature receiver changed the sender, semantic endpoints, or prefix decoders')
        target_model.load_state_dict(state['state'])
        if target_model.identity() != spec['teacher_codec_id']:
            raise ValueError('mature teacher checkpoint identity mismatch')
        del state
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
    noisy_anchor = plan.get('noisy_anchor')
    alternating = plan.get('alternating_paths')
    monitor_plan = anchor or receiver_only or alternating
    targets = {}
    codeword_targets = {}
    comparison_targets = {} if start_teacher is not None else targets
    for spec in parent['selected_scenes']:
        if spec['role'] == 'train':
            scene = endpoint_scene(spec, parent, model, out, stream_images=bool(monitor_plan))
            train_scenes[scene.name] = scene
            cameras[scene.name] = {str(c.image_name): c for c in scene.cameras}
            inputs[scene.name] = cache_frozen_inputs(model, scene, teacher)
            if monitor_plan:
                # Both training targets come from PLY/clean renders. Photo metrics
                # only need the separately loaded validation and test images.
                for camera in scene.cameras:
                    del camera.original_image
                targets[scene.name] = clean_target(model, scene, settings, inputs[scene.name])
                if codeword:
                    cached = validation_batches(target_model, scene, inputs[scene.name])
                    layout = layout_for(scene, 3, settings.seed, layers=3)
                    raw, _ = decode_cached(target_model, scene, cached, layout, settings.snr, settings.seed,
                                           noiseless=True)
                    codeword_targets[scene.name] = RenderReference(raw, scene.degree, scene.white_background)
                    if start_teacher is not None and not (out/'noisy_anchor_calibration.json').exists():
                        raw, _ = decode_cached(start_teacher, scene, cached, layout, settings.snr, settings.seed,
                                               noiseless=True)
                        comparison_targets[scene.name] = RenderReference(raw, scene.degree, scene.white_background)
                    del cached, raw
                print(f'{scene.name}: cached the frozen clean reconstruction', flush=True)
    del target_model, start_teacher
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

    def channel_update(row, anchor_weight=0., *, comparison=False):
        name, reference = row['scene'], row['reference_update']
        references = codeword_targets if codeword else targets
        if comparison:
            references = comparison_targets
        model.train()
        if plan['tier'] == 1:
            model.neighbor.eval()
        return update(model, train_scenes[name], plan['tier'], (reference-1)//len(train_scenes)+1,
            window(row), settings, path=row['path'], supervision=plan['attribute_supervision'], teacher=teacher,
            render_weights=plan['render_weights'], response_weight=plan['local_response']['weight'],
            response_seed=settings.seed+900001*reference, frozen_inputs=inputs[name], photo_rgb_weight=plan['photo_rgb_weight'],
            noisy_anchor=references[name] if anchor_weight else None, noisy_anchor_weight=anchor_weight)

    def finite(row, weight):
        name = row['scene']
        return finite_update(model, train_scenes[name], window(row), settings, inputs[name], targets[name], weight)

    weight = 0.
    if anchor or noisy_anchor:
        calibration_path = out/('finite_anchor_calibration.json' if anchor else 'noisy_anchor_calibration.json')
        if calibration_path.exists():
            calibration = read(calibration_path)
            if calibration['schedule_sha256'] != plan['schedule_sha256']:
                raise ValueError('calibration belongs to a different training schedule')
        else:
            if step:
                raise ValueError('resuming an anchor requires its original calibration')
            if calibration_from is not None:
                other = read(calibration_from/'plan.json')
                expected_plan = deepcopy(plan)
                expected_plan['arm'] = 'q3_rx_codeword25'
                expected_plan['noisy_anchor']['gradient_norm_ratio'] = .25
                if plan['arm'] != 'q3_rx_codeword50' or other != expected_plan:
                    raise ValueError('shared calibration requires a matched 25% codeword run')
                calibration = read(calibration_from/'noisy_anchor_calibration.json')
                if (calibration['schedule_sha256'] != plan['schedule_sha256'] or
                        len(calibration['windows']) != noisy_anchor['calibration_windows'] or
                        calibration['target_ratio'] != .25 or 'equivalent_teachers' not in calibration):
                    raise ValueError('invalid shared codeword calibration')
                set_ratio(calibration, noisy_anchor['gradient_norm_ratio'])
                calibration['calibration_from'] = str(calibration_from)
            elif anchor:
                calibration = calibrate(model, optimizer, device, history[:anchor['calibration_windows']],
                                        channel_update, finite, anchor['gradient_norm_ratio'])
            else:
                calibration = calibrate_noisy(model, optimizer, device, history[:noisy_anchor['calibration_windows']],
                                              channel_update, noisy_anchor['gradient_norm_ratio'],
                                              (lambda r,w: channel_update(r,w,comparison=True)) if codeword else None,
                                              reference='start_codeword' if plan['arm'] == MATURE_ARM else 'semantic')
            calibration['schedule_sha256'] = plan['schedule_sha256']
            json_write(calibration_path, calibration)
        if plan['arm'] == MATURE_ARM:
            comparison_targets.clear()
        weight = calibration['weight']
        if codeword and calibration['equivalent_teachers']:
            print('Teachers equivalent across all calibration windows; stopping before optimization.', flush=True)
            return
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError('anchor requires a positive calibrated weight')
        print(f'{plan["arm"]} fixed RGB coefficient {weight:.6g}', flush=True)

    def midpoint():
        marker = out/'evaluation'/f'monitor_{monitor_plan["monitor_step"]:06d}'/'summary.json'
        if marker.exists():
            return
        with preserved_rng(device):
            report = {}
            for name, scene in train_scenes.items():
                cache = validation_batches(model, scene, inputs[name])
                archive = read(Path(plan['source_run'])/'evaluation/q3_pass_2_end'/name/'summary.json')
                report[name] = monitor(model, scene, cache, settings, targets[name], archive)
        json_write(marker, report)
        print('midpoint validation completed', flush=True)

    if monitor_plan and step == monitor_plan['monitor_step']:
        midpoint()
    stop = len(history) if through_step is None else min(through_step, len(history))
    for i in range(step, stop):
        started = time.monotonic()
        row = history[i]
        name, reference = row['scene'], row['reference_update']
        if offsets is not None and torch.cuda.default_generators[index].get_offset() != offsets[i]:
            raise RuntimeError(f'receiver noise differs at update {i+1}')
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = channel_update(row, weight if noisy_anchor else 0.)
        if alternating:
            metrics['path'] = row['path']
            if i == 0 and not math.isclose(loss, row['loss'], rel_tol=1e-3, abs_tol=1e-7):
                raise RuntimeError('first AWGN update does not reproduce the archived q3 refinement')
        if noisy_anchor:
            metrics['awgn_loss'] = loss - metrics['weighted_noisy_anchor_loss']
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
        if monitor_plan and i+1 == monitor_plan['monitor_step']:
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


def main(run, out, arm, *, resume=False, device_name='cuda', through_step=None, train_only=False, yield_on=None,
         calibration_from=None, mature_teacher_run=None):
    run, out = run.resolve(), out.resolve()
    if run.is_relative_to(out) or out.is_relative_to(run):
        raise ValueError('experiment and source directories must be separate')
    if through_step is not None and through_step < 1:
        raise ValueError('checkpoint boundary must be positive')
    if yield_on is not None and yield_on.exists():
        return
    model, adam_state, parent, plan, history, initial_noise, end_rng = prepare(run, arm, mature_teacher_run)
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
              through_step, yield_on, calibration_from)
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


def compare_q3_receivers(control, trial, *, depth=False):
    a, b = [read(run/'plan.json') for run in (control, trial)]
    control_arm, trial_arm = a.pop('arm'), b.pop('arm')
    if depth:
        if (control_arm, trial_arm) != (ALTERNATING_Q3, DEEP_Q3) or b['channel'].pop('q3_decoder_extra_hidden', 0) != 64:
            raise ValueError('expected matched shallow and deep q3 alternating runs')
    else:
        if control_arm not in Q3_RECEIVER_ARMS or trial_arm not in Q3_RECEIVER_ARMS[1:] or control_arm == trial_arm:
            raise ValueError('expected distinct q3 decoder-only trials')
        a.pop('noisy_anchor', None)
        if not b.pop('noisy_anchor', None):
            raise ValueError('missing q3 receiver supervision')
    if a != b:
        raise ValueError('q3 comparison has unmatched plans')
    endpoints = [read(run/'complete.json') for run in (control, trial)]
    differences = {}
    for spec in a['selected_scenes']:
        name = spec['name']
        results = [read(run/'evaluation/test'/name/'summary.json') for run in (control, trial)]
        for result, endpoint in zip(results, endpoints):
            if any(row['codec_id'] != endpoint['codec_id'] for row in result['rows']):
                raise ValueError('q3 receiver results differ from the completed weights')
        matched = paired_results(results[1]['rows'], results[0], dict(b, control_codec_id=endpoints[0]['codec_id']),
                                 name, a['scene_records'][name]['test_view_names'])
        baseline, candidate = [sorted(result['rows'], key=lambda row: (row['path'], row['trial']))
                               for result in results]
        for original, anchored in zip(baseline, candidate, strict=True):
            for key in ('payload_complex_symbols', 'xyz_bytes', 'scale_stream_bytes'):
                if original['packet_measured'][key] != anchored['packet_measured'][key]:
                    raise ValueError('receiver-only trial changed the sender wire layout')
            if original['path'] == 'awgn' and not depth:
                for key in ('xyz.bin', 'scales.bin'):
                    left, right = [row['actual_delivery']['streams'][key]['source_sha256']
                                   for row in (original, anchored)]
                    if left != right:
                        raise ValueError('receiver-only trial changed transmitted side-file bytes')
        for path, metrics in [('finite_noiseless', ('versus_clean_mse',)),
                              ('awgn', ('versus_clean_mse', 'versus_finite_mse'))]:
            for key in metrics:
                v0, v1 = [fmean(r[key] for r in rows if r['path'] == path) for rows in (baseline, candidate)]
                matched[path][key] = dict(control=v0, trial=v1, change=v1-v0)
        differences[name] = matched
    filename = 'paired_q3_receivers.json' if control_arm == 'q3_rx_control' else f'paired_vs_{control_arm}.json'
    if depth:
        filename = 'paired_vs_500_step_control.json'
    json_write(trial/filename, dict(
        control=str(control), trial=str(trial), frozen_sha256=a['frozen_sha256'],
        control_id=endpoints[0]['codec_id'], trial_id=endpoints[1]['codec_id'], scenes=differences))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--pointwise-control', type=Path)
    parser.add_argument('--receiver-control', type=Path, action='append', help='completed matched q3 receiver run')
    parser.add_argument('--depth-control', type=Path, help='completed shallow alternating q3 run')
    parser.add_argument('--calibration-from', type=Path, help='reuse matched 25% codeword calibration for 50%')
    parser.add_argument('--mature-teacher-run', type=Path, help='completed decoder-only control used as frozen teacher')
    parser.add_argument('--through-step', type=int, help='save and yield the GPU at this optimizer step')
    parser.add_argument('--train-only', action='store_true', help='defer final digital delivery to a resumed run')
    parser.add_argument('--yield-on', type=Path, help='checkpoint and release the GPU when this file appears')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.depth_control and args.arm != DEEP_Q3:
        parser.error('--depth-control requires the deep q3 alternating run')
    if args.pointwise_control and args.arm != 'q1_spatial':
        parser.error('--pointwise-control belongs to q1_spatial')
    if args.receiver_control and args.arm not in Q3_RECEIVER_ARMS[1:]:
        parser.error('--receiver-control requires a q3 receiver teacher')
    if args.calibration_from and args.arm != 'q3_rx_codeword50':
        parser.error('--calibration-from requires q3_rx_codeword50')
    main(args.run, args.out, args.arm, resume=args.resume, through_step=args.through_step,
         train_only=args.train_only, yield_on=args.yield_on, calibration_from=args.calibration_from,
         mature_teacher_run=args.mature_teacher_run)
    if args.pointwise_control and (args.out/'complete.json').exists():
        compare_receivers(args.pointwise_control, args.out)
    if args.depth_control and (args.out/'complete.json').exists():
        compare_q3_receivers(args.depth_control, args.out, depth=True)
    if args.receiver_control and (args.out/'complete.json').exists():
        for control in args.receiver_control:
            compare_q3_receivers(control, args.out)
