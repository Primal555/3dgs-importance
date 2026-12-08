"""Factorial q1-prefix and semantic-decoder rollback on fixed joint checkpoints."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from .cli import device_for, seed_all
from .modular_config import ModularCodecConfig
from .modular_experiment import json_write
from .multiscene import manifest
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, state_digest
from .progressive_attribute_evaluation import decode_cached, layout_for, render_metrics
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_snr_check import endpoint_scene
from .progressive_photo_transfer import read
from .render_objective import spaced_indices
from .semantic_attribute_codec import SemanticAttributeCodec


PREFIX = ('encoders.0.', 'decoders.0.', 'symbol_power.0.')
SEMANTIC = ('semantic.semantic_decoder.',)
METRICS = ('source_psnr', 'photo_psnr')
AWGN = 'awgn'
PATHS = ('finite_noiseless', AWGN)
ARMS = ('before', 'after', 'rollback_q1', 'rollback_semantic', 'rollback_both')


def codec(plan, weights):
    slot = plan['semantic_slot']
    model = LayeredAttributeCodec(
        SemanticAttributeCodec(slot['arm'], ModularCodecConfig.from_dict(slot['config'])),
        LayerConfig(**plan['channel']))
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)


def make_arms(before, after):
    if before.keys() != after.keys() or any(before[k].shape != after[k].shape for k in after):
        raise ValueError('the two checkpoints have different parameter layouts')
    fixed = {key for key in after if not key.startswith(('encoders.', 'decoders.', *PREFIX, *SEMANTIC))}
    if any(not torch.equal(before[key], after[key]) for key in fixed):
        raise ValueError('semantic encoder, statistics or other frozen components changed')
    parts = {'rollback_q1': PREFIX, 'rollback_semantic': SEMANTIC, 'rollback_both': PREFIX+SEMANTIC}
    variants = {'before': before, 'after': after}
    for name, prefixes in parts.items():
        variants[name] = {key: before[key] if key.startswith(prefixes) else value
                          for key, value in after.items()}
    return variants


def check_archive(archive, trial_rows, identity, camera_names):
    rows = {(x['layer'], x['path'], x['trial']): x for x in archive['rows']}
    differences = []
    for trial in trial_rows:
        row = rows[trial['layer'], trial['path'], trial['trial']]
        if row['codec_id'] != identity or row['seed'] != trial['seed'] or row['scope'] != 'validation':
            raise ValueError('historical checkpoint, noise seed or split differs')
        names = {v['view']: v for v in row['views']}
        differences.append(dict(layer=trial['layer'], path=trial['path'], trial=trial['trial']))
        for key in METRICS:
            archived = fmean(names[name][key] for name in camera_names)
            delta = trial[key]-archived
            if trial['path'] == 'finite_noiseless' and abs(delta) > .02:
                raise ValueError(f'historical {key} failed to reproduce: {trial[key]} vs {archived}')
            differences[-1][key] = delta
    return differences


def summarize(arms):
    summary = {}
    for q in (2, 3):
        tiers = {}
        for path in PATHS:
            cells = {arm: [r for r in arms[arm] if (r['layer'], r['path']) == (q, path)] for arm in ARMS}
            result = {}
            for key in METRICS:
                mu = {arm: fmean(r[key] for r in rows) for arm, rows in cells.items()}
                result[key] = dict(means=mu, joint_change=mu['after']-mu['before'],
                                   gain_vs_after={arm: mu[arm]-mu['after'] for arm in ARMS[2:]},
                                   interaction=mu['rollback_both']-mu['rollback_q1']-mu['rollback_semantic']+mu['after'],
                                   paired_changes={arm: [r[key]-b[key] for r, b in zip(cells[arm], cells['after'], strict=True)]
                                                   for arm in ARMS[2:]})
            tiers[path] = result
        tiers['noise_gap'] = {key: {arm: tiers[PATHS[0]][key]['means'][arm]-tiers[AWGN][key]['means'][arm]
                                   for arm in ARMS} for key in METRICS}
        summary[str(q)] = tiers
    return summary


@torch.no_grad()
def evaluate_arm(model, scene, cached, cameras, settings):
    trials = []
    for q in (2, 3):
        layouts = layout_for(scene, q, settings.seed+700001, layers=3)
        for path in PATHS:
            for i in range(settings.trials if path == AWGN else 1):
                seed = settings.seed+1000+i
                raw, diagnostics = decode_cached(model, scene, cached, layouts, settings.snr, seed,
                                                 noiseless=path != AWGN)
                scores = render_metrics(raw, model, scene, cameras, None)
                trials.append(dict(layer=q, path=path, trial=i, seed=seed, **scores, diagnostics=diagnostics))
    return trials


def run(args):
    out = args.out.resolve()
    archives = args.archive.resolve()
    if out.is_relative_to(archives) or archives.is_relative_to(out):
        raise ValueError('diagnostic output must be separate from its archives')
    before, after = [torch.load(path, map_location='cpu', weights_only=True)
                     for path in (args.before, args.after)]
    if before['plan'] != after['plan'] or before['family'] != after['family']:
        raise ValueError('checkpoint plans differ')
    plan = before['plan']
    original_settings = plan['evaluation']
    settings = argparse.Namespace(**original_settings)
    if float(settings.snr) != 10. or plan['channel']['rates'] != [0, 8, 24, 48]:
        raise ValueError('expected the 10 dB private128 three-tier experiment')
    steps = [x['progress']['step'] for x in (before, after)]
    if steps[0] >= steps[1]:
        raise ValueError('the first checkpoint must precede the second')
    weights = make_arms(before['state'], after['state'])
    models = {arm: codec(plan, weights[arm]) for arm in ARMS}
    identities = {arm: model.identity() for arm, model in models.items()}
    scenes = [s for s in plan['selected_scenes'] if s['role'] == 'train']
    lookup = {s['name']: s for s in manifest(args.manifest)}
    specs = [dict(s, source=lookup[s['name']]['source'], ply=lookup[s['name']]['ply']) for s in scenes]
    info = dict(checkpoints=[str(args.before.resolve()), str(args.after.resolve())], steps=steps,
                model_ids=identities, clean_photo_supervision=plan.get('clean_photo_supervision'),
                snr_db=settings.snr, trials=settings.trials, validation_views=args.views,
                quality_scope='diagnostic; fixed decoded side information and paired attribute AWGN',
                archive_labels=[args.before_label, args.after_label], selected_scenes=specs)
    if args.dry_run:
        print(json.dumps(info, indent=2))
        return
    if out.exists() and read(out/'plan.json') != info:
        raise ValueError('diagnostic plan changed')
    json_write(out/'plan.json', info)
    device = device_for(args.device)
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    del weights, before, after
    models['before'].to(device)
    results = {}
    for spec in specs:
        scene = endpoint_scene(spec, plan, models['before'], out, stream_images=True)
        selected = spaced_indices(len(scene.val_cameras), args.views)
        cameras = [scene.val_cameras[i] for i in selected]
        names = [str(camera.image_name) for camera in cameras]
        cached = cache_scene(models['before'], scene)['batches']
        arms = {}
        for arm, model in models.items():
            result = out/scene.name/f'{arm}.json'
            if result.exists():
                a = read(result)
                if a['codec_id'] != identities[arm] or a['view_names'] != names:
                    raise ValueError('cached replay differs from the current model or cameras')
                rows = a['rows']
            else:
                model.to(device)
                print(f'{scene.name} {arm}', flush=True)
                rows = evaluate_arm(model, scene, cached, cameras, settings)
                result_data = dict(codec_id=identities[arm], view_names=names, rows=rows)
                if arm in ('before', 'after'):
                    tag = args.before_label if arm == 'before' else args.after_label
                    archive = read(archives/'evaluation'/tag/scene.name/'summary.json')
                    result_data['replay_minus_archive_db'] = check_archive(archive, rows, identities[arm], names)
                json_write(result, result_data)
                if arm != 'before':
                    model.cpu()
            arms[arm] = rows
        results[scene.name] = summarize(arms)
        json_write(out/scene.name/'summary.json', results[scene.name])
        del scene, cached
    json_write(out/'summary.json', results)
    json_write(out/'complete.json', dict(status='complete', steps=steps, scenes=list(results)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('before', 'after', 'archive', 'manifest', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--before-label', default='q3_pass_1_end')
    parser.add_argument('--after-label', default='joint_2_end')
    parser.add_argument('--views', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.views < 1:
        parser.error('views must be positive')
    run(args)
