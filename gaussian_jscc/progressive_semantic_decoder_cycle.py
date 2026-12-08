"""Insert decoder-only training before the second clean-photo joint stage."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from .cli import device_for, seed_all
from .modular_checkpoint import restore_rng
from .modular_experiment import json_write
from .multiscene import manifest
from .optimization import preserved_rng
from .perceptual_metrics import LPIPSEvaluator
from .progressive_attribute_channel import load_semantic_slot, state_digest
from .progressive_attribute_evaluation import assess
from .progressive_attribute_experiment import save
from .progressive_attribute_joint import (LAYOUTS, cache_frozen_inputs, rotation_visit,
                                           set_rotation_layout, update, validation_batches)
from .progressive_attribute_snr_check import endpoint_scene
from .progressive_photo_transfer import read, stage
from .progressive_semantic_decoder_adapt import paired
from .refinement_views import RefinementViewCycle
from .render_validation import append_json


FAMILY = 'semantic_decoder_inserted_cycle_v1'
DECODER = 'semantic_decoder'
JOINT = 'joint_2'
AWGN = 'awgn'
FINITE = 'finite_noiseless'


def joint_history(source, parent, scene_names, start_step):
    phase, = (row for row in parent['alternating_schedule'] if row['name'] == JOINT)
    if phase['start_step'] != start_step or phase['lane'] != 'joint':
        raise ValueError('the source checkpoint must immediately precede joint_2')
    offset = phase['reference_step']
    settings = parent['evaluation']
    history = []
    lines = (source/'metrics/loss.jsonl').read_bytes()
    for i, line in enumerate(lines.splitlines()[start_step:phase['end_step']]):
        row = json.loads(line)
        reference = offset+i
        visit, scene_index = divmod(reference, len(scene_names))
        path, path_visit = rotation_visit(visit, parent['finite_noiseless_every'])
        layout = LAYOUTS[path_visit % len(LAYOUTS)]
        expected = (JOINT, start_step+i+1, reference+1, scene_names[scene_index],
                    path, path_visit+1, layout)
        keys = ('phase', 'step', 'reference_update', 'scene', 'path', 'path_scene_step', 'layout')
        if (tuple(row[key] for key in keys) != expected or
                len(row['views']) != settings['views_per_step'] or 'clean_photo_mse' not in row):
            raise ValueError('archived joint rotation does not match the source plan')
        history.append({key: row[key] for key in (*keys, 'views')})
    if len(history) != phase['end_step']-start_step:
        raise ValueError('incomplete archived second joint stage')
    return history, sha256(lines).hexdigest()


def frozen_state(model, phase):
    names = ('semantic.semantic_decoder.',)
    if phase == JOINT:
        names += ('encoders.', 'decoders.')
    return state_digest({key: value for key, value in model.state_dict().items()
                         if not key.startswith(names)})


def report_validation(source, out, label, model, entries, settings, perceptual, source_id, *, final=False):
    device = next(model.parameters()).device
    with preserved_rng(device):
        for scene, cached, _, _ in entries.values():
            folder = out/'evaluation'/label/scene.name
            assess(model, scene, cached, settings, folder, scope='validation', layers=LAYOUTS,
                   perceptual=perceptual, detailed_attributes=True)
            result = read(folder/'summary.json')
            controls = {'start': ('q3_pass_1_end', source_id)}
            if final:
                controls['historical_joint_2'] = ('joint_2_end', None)
            for kind, (stage_label, baseline_id) in controls.items():
                baseline = read(source/'evaluation'/stage_label/scene.name/'summary.json')
                if baseline_id is None:
                    baseline_id = baseline['rows'][0]['codec_id']
                changes = paired(baseline, result, 'validation', scene, settings, baseline_id,
                                 layouts=LAYOUTS)
                json_write(folder/f'paired_vs_{kind}.json', changes)
                gains = ' '.join(f'{q}={r[AWGN]["photo_psnr"]["change"]:+.3f}'
                                 for q, r in changes['tiers'].items())
                clean = changes['clean']['photo_psnr']['change']
                print(f'{label} {scene.name} vs {kind}: AWGN photo {gains}; clean {clean:+.3f}', flush=True)


def run(args):
    source, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('source and output must be separate')
    model, parent, offset = stage(source, 'q3_pass_1')
    if offset != 1950 or parent['clean_photo_supervision']['weight'] != 1.:
        raise ValueError('requires the original 1950-step clean-photo checkpoint')
    source_id = model.identity()
    saved_start = torch.load(source/'checkpoints/q3_pass_1_end.pt', map_location='cpu', weights_only=True)
    source_progress = saved_start['progress']
    joint_adam = source_progress['paused_adam']['joint']
    joint_noise = source_progress['noise_states']['joint']
    old_specs = parent['selected_scenes']
    lookup = {s['name']: s for s in manifest(args.manifest)}
    specs = []
    for old in old_specs:
        new = lookup[old['name']]
        if new['role'] != old['role']:
            raise ValueError('scene role changed')
        for key in ('source', 'ply'):
            if not Path(new[key]).exists():
                raise FileNotFoundError(new[key])
        specs.append(dict(old, source=new['source'], ply=new['ply']))
    names = [s['name'] for s in specs if s['role'] == 'train']
    history, log_sha = joint_history(source, parent, names, offset)
    period = len(names)*len(LAYOUTS)*(parent['finite_noiseless_every']+1)
    if not 0 < args.decoder_steps <= len(history) or args.decoder_steps % period:
        raise ValueError(f'decoder steps must be a positive multiple of {period}, up to {len(history)}')
    decoder_history = history[:args.decoder_steps]
    end_decoder = offset+len(decoder_history)
    end_joint = end_decoder+len(history)
    settings = argparse.Namespace(**parent['evaluation'])
    settings.digital_python = str(args.digital_python.resolve())
    if not Path(settings.digital_python).is_file():
        raise FileNotFoundError(settings.digital_python)
    teacher, _ = load_semantic_slot(args.teacher.resolve())
    response = parent['local_response']
    if state_digest(teacher.state_dict()) != response['teacher_state_sha256']:
        raise ValueError('the original local-response teacher has changed')
    supervision = parent['attribute_supervision']
    scales = supervision['scales']
    stages = [(DECODER, offset, decoder_history), (JOINT, end_decoder, history)]
    plan = dict(parent, version=FAMILY, source_run=str(source), source_codec_id=source_id,
                source_step=offset, selected_scenes=specs, evaluation=vars(settings), total_updates=end_joint,
                updates_in_run=end_joint-offset,
                original_joint_history_sha256=log_sha, teacher_checkpoint=str(args.teacher.resolve()),
                inserted_schedule=[dict(name=name, start_step=first, updates=len(tasks),
                                        conditions=dict(Counter(f'{r["path"]}/{r["layout"]}' for r in tasks)))
                                   for name, first, tasks in stages],
                trainable='decoder only, then original rotating joint',
                sampling=dict(decoder='independent camera and noise streams, original layout/condition schedule',
                              joint='original view windows, AWGN RNG, reference updates and Adam state'))
    plan['source_alternating_schedule'] = plan.pop('alternating_schedule')
    plan['clean_photo_supervision'] = dict(parent['clean_photo_supervision'], phases='every update of both stages')
    for name in names:
        before = read(source/'evaluation/q3_pass_1_end'/name/'summary.json')
        if any(r['codec_id'] != source_id for r in before['rows']):
            raise ValueError('start checkpoint and archived validation differ')
    if args.dry_run:
        print('Verified source', offset, source_id, 'and original teacher', response['teacher_state_sha256'])
        print(json.dumps(plan['inserted_schedule'], indent=2))
        return
    if args.resume:
        if read(out/'plan.json') != plan:
            raise ValueError('resume configuration changed')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', plan)
    device = device_for(args.device)
    if device.type != 'cuda':
        raise ValueError('historical joint noise replay needs CUDA')
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    model.to(device).eval().requires_grad_(False)
    teacher.to(device).eval().requires_grad_(False)
    latest, logfile = out/'checkpoints/latest.pt', out/'metrics/loss.jsonl'
    logfile.parent.mkdir(exist_ok=True)
    saved = torch.load(latest, map_location='cpu', weights_only=True) if args.resume and latest.exists() else None
    progress = dict(step=offset, phase=DECODER, cycles={})
    if saved:
        if saved['plan'] != plan:
            raise ValueError('checkpoint plan mismatch')
        model.load_state_dict(saved['state'])
        progress = saved['progress']
    if logfile.exists():
        n = progress['step']-offset
        rows = logfile.read_text(encoding='utf8').splitlines()[:n]
        if len(rows) != n:
            raise ValueError('training log is shorter than its saved checkpoint')
        logfile.write_text(''.join(line+'\n' for line in rows), encoding='utf8')
    entries, cycles = {}, {}
    for spec in specs:
        if spec['role'] != 'train':
            continue
        scene = endpoint_scene(spec, parent, model, out, stream_images=True)
        camera_map = {str(c.image_name): c for c in scene.cameras}
        fixed = cache_frozen_inputs(model, scene, teacher)
        entries[scene.name] = scene, validation_batches(model, scene, fixed), fixed, camera_map
        for path in (AWGN, FINITE):
            key = f'{scene.name}:{path}'
            cycles[key] = RefinementViewCycle(list(camera_map), settings.seed, scene.name,
                                             f'{FAMILY}:{path}', progress['cycles'].get(key))
        print(f'{scene.name}: cached original semantic inputs and local-response teacher', flush=True)
    perceptual = LPIPSEvaluator(device) if settings.lpips else None
    for phase, first, tasks in stages:
        last = first+len(tasks)
        if progress['step'] > last:
            continue
        is_joint = phase == JOINT
        set_rotation_layout(model, 'mixed', train_channel=is_joint)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=parent['lr'])
        digest = frozen_state(model, phase)
        if saved and progress['phase'] == phase:
            if digest != progress['frozen_sha256']:
                raise RuntimeError('frozen model state differs from its checkpoint')
            optimizer.load_state_dict(saved['optimizer'])
            restore_rng(saved['rng'])
            saved = None
        else:
            if progress['step'] != first:
                raise ValueError('invalid stage transition')
            progress.update(phase=phase, frozen_sha256=digest)
            if is_joint:
                optimizer.load_state_dict(joint_adam)
                torch.cuda.set_rng_state(joint_noise, device)
            else:
                seed_all(settings.seed+700001)
        print(f'{phase}: global steps {first+1} to {last}', flush=True)
        midpoint = first+len(tasks)//2 if phase == DECODER else None
        if progress['step'] == midpoint:
            report_validation(source, out, 'semantic_decoder_midpoint', model, entries,
                              settings, perceptual, source_id)
        for index in range(progress['step']-first, len(tasks)):
            step = first+index+1
            row = tasks[index]
            name, path, layout = row['scene'], row['path'], row['layout']
            scene, _, fixed, camera_map = entries[name]
            if is_joint:
                cams = row['views']
            else:
                selected = cycles[f'{name}:{path}'].next(settings.views_per_step)
                available = list(camera_map)
                cams = [available[i] for i in selected]
            visit = row['path_scene_step']-1
            if path == FINITE:
                visit += parent['joint_awgn_steps_per_scene']
            layout_visit = visit*len(names)+names.index(name)+1 if layout == 'mixed' else visit+1
            start_time = time.perf_counter()
            set_rotation_layout(model, layout, train_channel=is_joint)
            optimizer.zero_grad(set_to_none=True)
            loss, terms = update(model, scene, layout, layout_visit, [camera_map[v] for v in cams],
                                 settings, path=path, supervision=supervision, teacher=teacher,
                                 render_weights=parent['render_weights'], response_weight=response['weight'],
                                 response_seed=settings.seed+900001*row['reference_update'],
                                 clean_photo=True, frozen_inputs=fixed)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            progress['step'] = step
            append_json(logfile, dict(step=step, phase=phase, phase_step=index+1, scene=name,
                                      path=path, layout=layout, views=cams, loss=loss, grad_norm=float(norm),
                                      reference_update=row['reference_update'],
                                      seconds=time.perf_counter()-start_time, **terms))
            if index == 0 or (index+1) % 10 == 0:
                print(f'{phase} {index+1}/{len(tasks)} {name} {path} {layout} loss={loss:.7g}', flush=True)
            if index == 0 or (index+1) % 100 == 0 or step in (midpoint, last):
                if frozen_state(model, phase) != digest:
                    raise RuntimeError('a frozen module changed')
                progress['cycles'] = {key: cycle.state_dict() for key, cycle in cycles.items()}
                save(latest, model, optimizer, progress, plan, scales)
            if step == midpoint:
                report_validation(source, out, 'semantic_decoder_midpoint', model, entries,
                                  settings, perceptual, source_id)
        save(out/f'checkpoints/{phase}_end.pt', model, optimizer, progress, plan, scales)
        report_validation(source, out, f'{phase}_end', model, entries, settings, perceptual,
                          source_id, final=is_joint)
    save(out/'checkpoints/final.pt', model, optimizer, progress, plan, scales)
    entries.clear()
    del scene, fixed, camera_map
    torch.cuda.empty_cache()
    for spec in specs:
        scene = endpoint_scene(spec, parent, model, out, stream_images=True)
        cached = validation_batches(model, scene, cache_frozen_inputs(model, scene, None))
        assess(model, scene, cached, settings, out/'evaluation/test'/scene.name,
               scope='test', layers=LAYOUTS, perceptual=perceptual, actual=True,
               detailed_attributes=True)
        del scene, cached
    json_write(out/'complete.json', dict(status='complete', step=end_joint, source_step=offset,
                                        codec_id=model.identity(), frozen_sha256=progress['frozen_sha256'],
                                        version=FAMILY))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('run', 'out', 'manifest', 'teacher', 'digital-python'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--decoder-steps', type=int, default=480)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
