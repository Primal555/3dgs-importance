"""Relearn only q3 on the completed 48-symbol codec with paired spatial controls."""
import argparse
import gc
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from .budgeted_allocation_kernel import rng_state, set_rng
from .cli import device_for, seed_all
from .modular_experiment import json_write
from .perceptual_metrics import LPIPSEvaluator
from .progressive_attribute_channel import configure_stage, frozen_digest, load_semantic_slot, state_digest
from .progressive_attribute_evaluation import assess
from .progressive_attribute_experiment import cache_scene, save, train_update
from .progressive_attribute_preflight import verify_execution
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .progressive_pair_channel import make_pair_codec
from .refinement_views import RefinementViewCycle
from .render_validation import append_json


MODES = ('pointwise', 'random', 'nearest')


def save_states(path, models, optimizers, cycles, step, plan, frozen):
    states = {}
    for mode, model in models.items():
        if frozen_digest(model) != frozen[mode]:
            raise RuntimeError(f'frozen parameters changed in {mode}')
        states[mode] = dict(weights=model.state_dict(), adam=optimizers[mode].state_dict())
    checkpoint = dict(step=step, states=states, plan=plan, cycles={k: v.state_dict() for k, v in cycles.items()})
    tmp = path.with_suffix('.tmp')
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def train(args, out, parent, settings, models, plan, device):
    latest = out/'checkpoints/latest.pt'
    latest.parent.mkdir(exist_ok=True)
    saved = torch.load(latest, map_location='cpu', weights_only=True) if args.resume and latest.exists() else None
    step = saved['step'] if saved else 0
    total = args.bootstrap_steps + args.render_steps
    if saved and (saved['plan'] != plan or not 1 <= step <= total):
        raise ValueError('incompatible paired q3 checkpoint')
    optimizers = {m: configure_stage(model, 3, 1e-4) for m, model in models.items()}
    frozen = {m: frozen_digest(model) for m, model in models.items()}
    if saved:
        for mode, model in models.items():
            state = saved['states'][mode]
            model.load_state_dict(state['weights'])
            optimizers[mode].load_state_dict(state['adam'])
            if frozen_digest(model) != frozen[mode]:
                raise ValueError('frozen prefix differs from the original codec')
    if step == total:
        return
    reference, _ = load_semantic_slot(parent['semantic_slot']['checkpoint'])
    if state_digest(reference.state_dict()) != parent['local_response']['teacher_state_sha256']:
        raise ValueError('local response teacher does not match the mainline')
    reference.to(device).eval().requires_grad_(False)
    scenes, caches, cycles = [], {}, {}
    for spec in (s for s in parent['selected_scenes'] if s['role'] == 'train'):
        scene = endpoint_scene(spec, parent, models['pointwise'], out, stream_images=True)
        for camera in scene.cameras:
            del camera.original_image
        caches[scene.name] = cache_scene(models['pointwise'], scene, local_response=True, response_teacher=reference)
        if not scenes and step == 0:
            checks = {mode: verify_execution(model, scene, caches[scene.name]['batches'], settings, out)
                      for mode, model in models.items()}
            json_write(out/'execution_checks.json', checks)
        scenes.append(scene)
        for phase in ('bootstrap', 'render'):
            key = phase+'/'+scene.name
            cycles[key] = RefinementViewCycle(scene.record['train_view_names'], settings.seed, scene.name, 3,
                                               saved['cycles'][key] if saved else None)
    del saved, reference
    if any(n <= 0 or n % len(scenes) for n in (args.bootstrap_steps, args.render_steps)):
        raise ValueError('each training phase must contain complete sweeps over scenes')
    log = out/'loss.jsonl'
    if args.resume and (step or log.exists()):
        lines = log.read_bytes().splitlines(keepends=True)
        if len(lines) < step:
            raise ValueError('training log is shorter than the checkpoint')
        tmp = log.with_suffix('.tmp')
        tmp.write_bytes(b''.join(lines[:step]))
        tmp.replace(log)
    scales = parent['attribute_supervision']['scales']
    for current in range(step+1, total+1):
        phase = 'bootstrap' if current <= args.bootstrap_steps else 'render'
        if current == args.bootstrap_steps+1:
            optimizers = {m: configure_stage(model, 3, 1e-5) for m, model in models.items()}
        within = current if phase == 'bootstrap' else current-args.bootstrap_steps
        visit, index = divmod(within-1, len(scenes))
        scene = scenes[index]
        cycle = cycles[phase+'/'+scene.name]
        cameras = [scene.cameras[i] for i in cycle.next(settings.views_per_step)]
        # A local per-step stream makes every codebook see the same physical noise, including across restart.
        generator = torch.Generator(device=device).manual_seed(settings.seed + 1000003*current)
        initial = generator.get_state()
        after = None
        records = {}
        for mode, model in models.items():
            set_rng(initial, device)
            opt = optimizers[mode]
            opt.zero_grad(set_to_none=True)
            loss, metrics = train_update(model, scene, caches[scene.name], dict(stage=3, phase=phase),
                visit+1, cameras, scales, settings, index, global_step=current)
            if not math.isfinite(float(loss)):
                raise RuntimeError(f'nonfinite {mode} loss at step {current}')
            end = rng_state(device)
            if after is not None and not torch.equal(after, end):
                raise RuntimeError('training arms used different receiver noise streams')
            after = end
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            opt.step()
            records[mode] = dict(loss=float(loss), grad_norm=float(norm), **metrics)
        append_json(log, dict(step=current, phase=phase, scene=scene.name, visit=visit+1,
                              views=[str(c.image_name) for c in cameras], arms=records))
        if current == 1 or current % (50 if phase == 'bootstrap' else 10) == 0:
            values = ' '.join(f'{m}={x["loss"]:.6g}' for m, x in records.items())
            print(f'{current}/{total} {phase} {scene.name} {values}', flush=True)
        if current == 1 or current % 100 == 0 or current in (args.bootstrap_steps, total):
            save_states(latest, models, optimizers, cycles, current, plan, frozen)
        if current == args.bootstrap_steps:
            save_states(out/'checkpoints/bootstrap_end.pt', models, optimizers, cycles, current, plan, frozen)


def compare(results, scene, trials):
    expected = {('finite_noiseless', 0)} | {('awgn', i) for i in range(trials)}
    by_mode = {mode: {(r['path'], r['trial']): r for r in rows} for mode, rows in results.items()}
    if any(set(index) != expected or len(results[m]) != len(expected) for m, index in by_mode.items()):
        raise ValueError('incomplete paired q3 assessment')
    report = {}
    for path in ('finite_noiseless', 'awgn'):
        keys = sorted(k for k in expected if k[0] == path)
        for k in keys:
            reference = by_mode['pointwise'][k]
            for index in by_mode.values():
                r = index[k]
                if (r['scene'] != scene.name or r['layer'] != 3 or r['seed'] != reference['seed']
                    or r['snr_db'] != reference['snr_db'] or r['packet_measured']['payload_complex_symbols'] != 48*len(scene.raw)
                    or [v['view'] for v in r['views']] != scene.record['test_view_names']):
                    raise ValueError('q3 packet budget, cameras or noise seed changed')
        summary = {}
        for mode,index in by_mode.items():
            rows = [index[k] for k in keys]
            metrics = {m: fmean(r[m] for r in rows) for m in
                       ('photo_psnr','source_psnr','photo_mse','versus_clean_mse','versus_finite_mse') if m in rows[0]}
            metrics['uses_per_attempt'] = [r['accounting']['total_channel_uses'] for r in rows]
            metrics['mean_transmitted_complex_power'] = fmean(r['diagnostics']['transmitted_power'] for r in rows)
            if path == 'awgn':
                success = [r['actual_delivery'] for r in rows if r['actual_delivery']['status']=='success']
                metrics.update(attempts=len(rows), successes=len(success),
                               delivered_photo_psnr=fmean(r['metrics']['photo_psnr'] for r in success) if success else None)
            summary[mode] = metrics
        changes = {}
        for control in ('random','pointwise'):
            changes[control] = [by_mode['nearest'][k]['photo_psnr']-by_mode[control][k]['photo_psnr'] for k in keys]
        report[path] = dict(arms=summary, nearest_minus_control_photo_db=changes)
    return report


def main(args):
    run, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('use separate experiment and source directories')
    base, parent, settings, identity = load_endpoint(run)
    if not parent.get('clean_photo_supervision') or not base.layer_config.neighbor_mixed_only:
        raise ValueError('expected completed private128 clean-photo alternating codec')
    settings.__dict__.update(parent['render_weights'])
    settings.grouped_attribute_supervision = False
    settings.record_symbol_diagnostics = False
    settings.local_response_weight = parent['local_response']['weight']
    seed_all(settings.seed)
    torch.set_num_threads(settings.cpu_threads)
    device = device_for(args.device)
    neighbor = bool(base.neighbor_enabled)
    models = {mode: make_pair_codec(base, mode, settings.seed).to(device) for mode in MODES}
    plan = json.loads(json.dumps(dict(version='progressive_q3_pair_v1', source_run=str(run), source_codec_id=identity,
        bootstrap_steps=args.bootstrap_steps, render_steps=args.render_steps, channels={m:v.layer_config.to_dict() for m,v in models.items()},
        source_step=parent['total_updates'], training_path='awgn', bootstrap_lr=1e-4, render_lr=1e-5,
        trainable='reset third channel encoder and decoder; frozen original semantic codec and first two channel tiers',
        evaluation=vars(settings), **{k:parent[k] for k in ('selected_scenes','scene_records','local_response',
            'cost_protocol','attribute_supervision','semantic_slot','render_weights')})))
    if args.resume:
        if json.loads((out/'plan.json').read_text(encoding='utf8')) != plan:
            raise ValueError('resume plan differs')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', plan)
    del base
    train(args, out, parent, settings, models, plan, device)
    if args.train_only:
        return
    total = args.bootstrap_steps + args.render_steps
    for mode, model in models.items():
        model.neighbor_enabled.fill_(neighbor)
        model.eval().requires_grad_(False)
        arm_plan = dict(plan, channel=model.layer_config.to_dict(), arm=mode)
        save(out/mode/'checkpoints/final.pt', model, None, dict(step=total), arm_plan, parent['attribute_supervision']['scales'])
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    perceptual = LPIPSEvaluator(device) if settings.lpips else None
    summary = {}
    for spec in parent['selected_scenes']:
        scene = endpoint_scene(spec, parent, models['pointwise'], out, stream_images=True)
        cache = cache_scene(models['pointwise'], scene)['batches']
        rows = {m:assess(model, scene, cache, settings, out/'evaluation'/m/scene.name, scope='test',
                         layers=(3,), actual=True, paired_reconstruction=True, perceptual=perceptual)
                for m,model in models.items()}
        summary[scene.name] = compare(rows, scene, settings.trials)
        json_write(out/'paired_results.json', summary)
        del cache, rows, scene
        gc.collect()
    json_write(out/'complete.json', dict(status='complete', step=args.bootstrap_steps+args.render_steps,
                                         codec_ids={m:model.identity() for m,model in models.items()}))
    for mode, model in models.items():
        json_write(out/mode/'complete.json', dict(status='complete', step=total, codec_id=model.identity()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bootstrap-steps', type=int, default=8000)
    parser.add_argument('--render-steps', type=int, default=500)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
