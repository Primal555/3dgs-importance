"""Channel-only SNR adaptation of private128 alternating checkpoints."""
import argparse
from copy import copy, deepcopy
import json
from pathlib import Path
import random

import torch

from .cli import device_for, seed_all
from .modular_checkpoint import restore_rng
from .modular_experiment import json_write
from .optimization import preserved_rng
from .progressive_attribute_channel import load_semantic_slot, state_digest
from .progressive_attribute_evaluation import assess, decode_cached, layout_for, render_metrics
from .progressive_attribute_experiment import save
from .progressive_attribute_joint import LAYOUTS, cache_frozen_inputs, update, validation_batches
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint, summarize
from . import progressive_multisnr_stages as stages
from .refinement_views import RefinementViewCycle
from .render_validation import append_json


TRAIN_SNR = (5, 10, 15)
TEST_SNR = (5, 7.5, 10, 12.5, 15)
MONITORS = (144, 360)
ROUNDS = 25


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def scene_schedule(scene, seed):
    rng = random.Random(f'{seed}:{scene}:rate-snr')
    events = []
    awgn = finite = 0
    for _ in range(ROUNDS):
        layouts = rng.sample(LAYOUTS, len(LAYOUTS))
        snrs = rng.sample(TRAIN_SNR, len(TRAIN_SNR))
        for shift in range(len(snrs)):
            for index, layout in enumerate(layouts):
                events.append((layout, snrs[(shift+index) % len(snrs)], 'awgn'))
                awgn += 1
                if awgn % 5 == 0:
                    events.append((LAYOUTS[finite % len(LAYOUTS)], 10, 'finite_noiseless'))
                    finite += 1
    return events


def activate(model, layout):
    model.eval().requires_grad_(False)
    modules = (model.neighbor,) if layout == 'mixed' else (model.encoders[layout-1], model.decoders[layout-1])
    for module in modules:
        module.train().requires_grad_(True)


@torch.no_grad()
def check_start(model, scene, settings, run, identity, milestone='mixed_end', frozen_inputs=None):
    archived = read(run/'evaluation'/milestone/scene.name/'summary.json')
    cached = validation_batches(model, scene, frozen_inputs)
    errors = {}
    for layout in LAYOUTS:
        row = next(r for r in archived['rows'] if (r['layer'], r['path'], r['trial']) == (layout, 'awgn', 0))
        if row['codec_id'] != identity or row['scope'] != 'validation' or row['snr_db'] != 10:
            raise ValueError('initial verification requires the final alternating validation weights')
        layouts = layout_for(scene, layout, settings.seed+700001, layers=3)
        raw, _ = decode_cached(model, scene, cached, layouts, 10, settings.seed+1000)
        views = render_metrics(raw, model, scene, scene.val_cameras, None)['views']
        if [v['view'] for v in views] != [v['view'] for v in row['views']]:
            raise ValueError('initial validation views changed')
        error = max(abs(v['photo_psnr']-w['photo_psnr']) for v, w in zip(views, row['views']))
        if error > .005:
            raise ValueError(f'{scene.name} {layout}: 10 dB initial photo PSNR differs by {error} dB')
        errors[str(layout)] = error
    return errors


def measurements(model, scene, cached, settings, dest, physical, condition, *, final, actual, finite):
    cfg = copy(settings)
    cfg.snr = physical
    paths = ('finite_noiseless', 'awgn') if finite else ('awgn',)
    rows = assess(model, scene, cached, cfg, dest, scope='test' if final else 'validation',
                  layers=LAYOUTS, condition_snr=condition, actual=actual, paths=paths)
    return summarize(rows)


def evaluate(model, original, scene, settings, baseline, dest, final, frozen_inputs=None):
    cached = validation_batches(model, scene, frozen_inputs)
    result = {}
    archived = read(baseline/scene.name/'matrix.json')['conditions'] if final else {}
    for snr in TEST_SNR if final else (10, 15):
        label = f'{snr:g}_at_{snr:g}'
        matched = measurements(model, scene, cached, settings, dest/label, snr, snr,
                               final=final, actual=final, finite=final or snr == 10)
        result[label] = matched
        if final:
            fixed_label = f'10_at_{snr:g}'
            fixed = matched if snr == 10 else measurements(
                model, scene, cached, settings, dest/fixed_label, snr, 10, final=True, actual=False, finite=False)
            result[fixed_label] = fixed
            old = archived.get(fixed_label)
            if old is None:
                if snr in TRAIN_SNR:
                    raise ValueError(f'missing archived control {fixed_label}')
                old = measurements(original, scene, cached, settings, dest/'original'/fixed_label,
                                   snr, 10, final=True, actual=False, finite=False)
            def awgn(rows):
                return {r['layout']: r['reliable_side_photo_psnr'] for r in rows if r['path'] == 'awgn'}
            trained, fixed_trained, fixed_original = map(awgn, (matched, fixed, old))
            result[f'photo_gain_{snr:g}'] = {str(q): dict(
                vs_original_fixed10_db=trained[q]-fixed_original[q],
                vs_trained_fixed10_db=trained[q]-fixed_trained[q]) for q in LAYOUTS}
        json_write(dest/'matrix.json', result)


def main(run, baseline, out, device_name='cuda', resume=False, *, staged=False, source_stage=None):
    run, out = run.resolve(), out.resolve()
    if staged != (baseline is None) or (source_stage and not staged):
        raise ValueError('use --baseline for the 720-step run or --staged for sequential refinement')
    if baseline is not None:
        baseline = baseline.resolve()
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (run, baseline) if p is not None):
        raise ValueError('adaptation output must be separate from both inputs')
    milestone = 'mixed_end'
    if source_stage:
        from .progressive_photo_transfer import stage
        model, parent, source_step = stage(run, source_stage)
        settings = argparse.Namespace(**parent['evaluation'])
        identity = model.identity()
        milestone = source_stage+'_end'
    else:
        model, parent, settings, identity = load_endpoint(run)
        source_step = parent['total_updates']
    if (parent['version'] != 'progressive_attribute_alternating_v1'
            or (not source_stage and not model.neighbor_enabled.item())
            or not model.layer_config.neighbor_mixed_only):
        raise ValueError('expected the three-tier alternating model with mixed-only neighbor')
    if staged:
        if not parent.get('clean_photo_supervision') or settings.snr != 10:
            raise ValueError('staged training requires the 10 dB clean-photo alternating weights')
    else:
        archive = read(baseline/'plan.json')
        if (read(baseline/'complete.json') != dict(status='complete', codec_id=identity)
                or archive['seed'] != settings.seed or archive['trials'] != settings.trials
                or archive['reference_condition_db'] != 10):
            raise ValueError('paired SNR baseline mismatch')
    settings.record_symbol_diagnostics = False
    settings.lpips = False
    torch.set_num_threads(settings.cpu_threads)
    device = device_for(device_name)
    seed_all(settings.seed)
    response = parent['local_response']
    supervision = dict(parent['attribute_supervision'], semantic_anchor_weight=0.)
    specs = parent['selected_scenes']
    train_specs = [s for s in specs if s['role'] == 'train']
    schedule = stages.staged_schedule if staged else scene_schedule
    schedules = [schedule(s['name'], settings.seed) for s in train_specs]
    total = sum(map(len, schedules))
    plan = dict(version='progressive_attribute_multisnr_v1', source_run=str(run), source_codec_id=identity,
                paired_baseline=str(baseline), train_snr=list(TRAIN_SNR), test_snr=list(TEST_SNR),
                rounds_per_scene=ROUNDS, finite_every=5, lr=1e-5, total_updates=total, monitors=list(MONITORS),
                trainable='q1/q2/q3 active increment only; mixed neighbor only; persistent Adam',
                objective='source rendering MSE + weighted SSIM loss, latent MSE, attributes and local response',
                frozen_semantic_sha256=state_digest(model.semantic.state_dict()), device=device_name,
                attribute_supervision=supervision, evaluation=vars(settings).copy(),
                **{k: parent[k] for k in ('channel','semantic_slot','selected_scenes','scene_records',
                                          'cost_protocol','local_response','render_weights')})
    if staged:
        for key in ('paired_baseline', 'rounds_per_scene', 'finite_every'):
            del plan[key]
        plan.update(version='progressive_attribute_multisnr_staged_v1', source_milestone=milestone,
                    source_step=source_step, layouts=list(LAYOUTS), steps_per_layout=stages.GLOBAL_STEPS_PER_LAYOUT,
                    rounds_per_scene_per_layout=stages.ROUNDS_PER_LAYOUT, finite_condition_db=10,
                    test_snr=list(TRAIN_SNR), monitors=list(range(0, total+1, stages.MONITOR_INTERVAL)))
    if resume:
        if read(out/'plan.json') != plan:
            raise ValueError('resume plan mismatch')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', plan)
    model.to(device)
    original = None if staged else deepcopy(model).eval().requires_grad_(False)
    teacher, _ = load_semantic_slot(parent['semantic_slot']['checkpoint'])
    if state_digest(teacher.state_dict()) != response['teacher_state_sha256']:
        raise ValueError('local response teacher mismatch')
    teacher.to(device)
    optimizer = torch.optim.Adam([*model.encoders.parameters(), *model.decoders.parameters(),
                                  *model.neighbor.parameters()], lr=plan['lr'])
    train = [endpoint_scene(s, parent, model, out) for s in train_specs]
    if len(train) != 2:
        raise ValueError('expected two training scenes')
    log = out/'metrics/loss.jsonl'
    log.parent.mkdir(exist_ok=True)
    latest = out/'checkpoints/latest.pt'
    progress = dict(step=0, cycles={})
    if resume and latest.exists():
        ck = torch.load(latest, map_location='cpu', weights_only=True)
        if ck['plan'] != plan:
            raise ValueError('checkpoint plan mismatch')
        model.load_state_dict(ck['state'])
        optimizer.load_state_dict(ck['optimizer'])
        progress = ck['progress']
        restore_rng(ck['rng'])
    if resume:
        rows = log.read_bytes().splitlines(keepends=True) if log.exists() else []
        if len(rows) < progress['step']:
            raise ValueError('missing training records')
        tmp = log.with_suffix('.tmp')
        tmp.write_bytes(b''.join(rows[:progress['step']]))
        tmp.replace(log)
    cycles = {s.name: RefinementViewCycle([str(c.image_name) for c in s.cameras], settings.seed, s.name,
                                          'multi_snr', progress['cycles'].get(s.name)) for s in train}

    def checkpoint(label):
        if state_digest(model.semantic.state_dict()) != plan['frozen_semantic_sha256']:
            raise RuntimeError('semantic weights changed')
        progress['cycles'] = {name: c.state_dict() for name, c in cycles.items()}
        save(out/'checkpoints'/f'{label}.pt', model, optimizer, progress, plan, supervision['scales'])

    model.eval()
    cache_teacher = teacher if progress['step'] < total else None
    frozen_inputs = {s.name: cache_frozen_inputs(model, s, cache_teacher) for s in train}
    for step in range(progress['step'], plan['total_updates']):
        if step == 0:
            with preserved_rng(device):
                errors = {s.name: check_start(model, s, settings, run, identity, milestone, frozen_inputs[s.name])
                          for s in train}
            json_write(out/'initial_10db.json', errors)
            print(f'Initial 10 dB max per-view photo errors: {errors}', flush=True)
        if step in plan['monitors']:
            with preserved_rng(device):
                for scene in train:
                    dest = out/'validation'/str(step)/scene.name
                    if staged:
                        stages.stage_evaluation(model, scene, settings, dest, stages.stage_layers(step), step=step,
                                                frozen_inputs=frozen_inputs[scene.name])
                    else:
                        evaluate(model, original, scene, settings, baseline, dest, False, frozen_inputs[scene.name])
        visit, idx = divmod(step, len(train))
        scene = train[idx]
        layout, snr, path = schedules[idx][visit]
        if staged and layout == 'mixed':
            model.neighbor_enabled.fill_(True)
        cams = [scene.cameras[i] for i in cycles[scene.name].next(settings.views_per_step)]
        activate(model, layout)
        if staged and step % stages.GLOBAL_STEPS_PER_LAYOUT == 0:
            progress['frozen_stage_weights'] = state_digest({
                name: p for name, p in model.named_parameters() if not p.requires_grad})
        optimizer.zero_grad(set_to_none=True)
        cfg = copy(settings)
        cfg.snr = snr
        loss, metrics = update(model, scene, layout, step+1, cams, cfg, path=path, supervision=supervision,
                               teacher=teacher, render_weights=parent['render_weights'], frozen_inputs=frozen_inputs[scene.name],
                               response_weight=response['weight'], response_seed=settings.seed+900001*(step+1))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        progress['step'] = step+1
        append_json(log, dict(step=step+1, scene=scene.name, layout=layout, physical_snr_db=snr if path=='awgn' else None,
                              condition_snr_db=snr, path=path, loss=loss, grad_norm=float(norm),
                              views=[str(c.image_name) for c in cams], **metrics))
        if step == 0 or (step+1) % 10 == 0:
            print(f'{step+1}/{total} {scene.name} layout={layout} {path} {snr} dB loss={loss:.7g}', flush=True)
        if staged and (step+1) % stages.GLOBAL_STEPS_PER_LAYOUT == 0:
            frozen = state_digest({name: p for name, p in model.named_parameters() if not p.requires_grad})
            if frozen != progress['frozen_stage_weights']:
                raise RuntimeError(f'frozen weights changed while refining layout {layout}')
            checkpoint(f'layout_{layout}_end')
        if (step+1) % 12 == 0 or step+1 in plan['monitors'] or step+1 == total:
            checkpoint('latest')
    checkpoint('final')
    if staged:
        for scene in train:
            stages.stage_evaluation(model, scene, settings, out/'validation'/str(total)/scene.name, LAYOUTS,
                                    step=total, frozen_inputs=frozen_inputs[scene.name])
    by_name = {s.name:s for s in train}
    for spec in specs:
        scene = by_name.get(spec['name'])
        if scene is None:
            scene = endpoint_scene(spec, parent, model, out)
        dest = out/'evaluation/final'/scene.name
        if staged:
            stages.stage_evaluation(model, scene, settings, dest, LAYOUTS, final=True,
                                    frozen_inputs=frozen_inputs.get(scene.name))
        else:
            evaluate(model, original, scene, settings, baseline, dest, True, frozen_inputs.get(scene.name))
    json_write(out/'complete.json', dict(status='complete', step=progress['step'], codec_id=model.identity(),
                                         rates=list(model.layer_config.rates)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--baseline', type=Path)
    mode.add_argument('--staged', action='store_true')
    parser.add_argument('--source-stage', choices=['q3_pass_1'])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    main(args.run, args.baseline, args.out, args.device, args.resume,
         staged=args.staged, source_stage=args.source_stage)
