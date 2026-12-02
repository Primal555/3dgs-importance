"""Condition-balanced, sequential private128 channel refinement."""
from copy import copy
from dataclasses import asdict
import hashlib
import json
import random

from comparison_baselines.digital_link import LinkConfig
from .modular_experiment import json_write
from .progressive_attribute_channel import state_digest
from .progressive_attribute_evaluation import assess
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_joint import LAYOUTS
from .progressive_attribute_snr_check import summarize


CONDITIONS = ((5, 'awgn'), (10, 'awgn'), (15, 'awgn'), (10, 'finite_noiseless'))
ROUNDS_PER_LAYOUT = 250
GLOBAL_STEPS_PER_LAYOUT = 2 * len(CONDITIONS) * ROUNDS_PER_LAYOUT
MONITOR_INTERVAL = 500


def staged_schedule(scene, seed):
    rng = random.Random(f'{seed}:{scene}:sequential-rate-snr')
    events = []
    for layout in LAYOUTS:
        for _ in range(ROUNDS_PER_LAYOUT):
            for snr, path in rng.sample(CONDITIONS, len(CONDITIONS)):
                events.append((layout, snr, path))
    return events


def stage_layers(step):
    if step % GLOBAL_STEPS_PER_LAYOUT == 0:
        return LAYOUTS
    return (LAYOUTS[step // GLOBAL_STEPS_PER_LAYOUT],)


def prefix_signature(model, layer, scene, settings, plan_hash):
    prefixes = ('semantic.',) + tuple(f'{module}.{i}.' for i in range(layer)
                                      for module in ('encoders', 'decoders'))
    weights = state_digest({k: v for k, v in model.state_dict().items() if k.startswith(prefixes)})
    spec = [weights, model.cfg.to_dict(), model.layer_config.to_dict(), model.semantic.arm,
            layer, scene.record, vars(settings), plan_hash, asdict(LinkConfig())]
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def frozen_trials(source, key, proof, layer, paths, scene, settings, label):
    summary = source/key/'summary.json'
    if not summary.is_file():
        return None
    data = summary.read_bytes()
    if hashlib.sha256(data).hexdigest() != proof['summaries'].get(key):
        return None
    rows = json.loads(data)['rows']
    selected = {}
    for row in rows:
        if row['layer'] != layer:
            continue
        trial = row['trial']
        if (row['scene'] != scene.name or row['scope'] != 'validation' or 'quality_source' in row
                or row['codec_id'] != proof['codec_id'] or row['seed'] != settings.seed+1000+trial
                or row['snr_db'] != settings.snr or row['condition_snr_db'] != label
                or [v['view'] for v in row['views']] != scene.record['validation_view_names']):
            return None
        selected[row['path'], trial] = dict(row, quality_source={'step': proof['step'], 'codec_id': row['codec_id']})
    expected = {(path, i) for path in paths for i in range(1 if path == 'finite_noiseless' else settings.trials)}
    return selected if selected.keys() == expected else None


def stage_evaluation(model, scene, settings, dest, layouts, *, final=False, step=None):
    cached = cache_scene(model, scene)['batches']
    cfg = copy(settings)
    result = {}
    sources = {}
    proof = None
    if (not final and step and step % GLOBAL_STEPS_PER_LAYOUT == 0
            and model.layer_config.neighbor_mixed_only):
        # A completed tier's prefix stays fixed throughout the subsequent stages.
        validation = dest.parent.parent
        plan_hash = hashlib.sha256((validation.parent/'plan.json').read_bytes()).hexdigest()
        for layer in (1, 2, 3):
            source_step = layer * GLOBAL_STEPS_PER_LAYOUT
            if source_step > step or layer not in layouts:
                continue
            signature = prefix_signature(model, layer, scene, settings, plan_hash)
            if source_step == step:
                proof = dict(step=step, signature=signature, codec_id=model.identity(), summaries={})
                continue
            source = validation/str(source_step)/scene.name
            marker = source/'frozen_prefix.json'
            if marker.is_file():
                saved = json.loads(marker.read_bytes())
                if saved['signature'] == signature and saved['step'] == source_step:
                    sources[layer] = source, saved
    for physical in (10, 5, 15):
        cfg.snr = physical
        for label in ((10,) if physical == 10 else (physical, 10)):
            key = f'{label}_at_{physical}'
            paths = ('finite_noiseless', 'awgn') if physical == 10 else ('awgn',)
            previous = {layer: frozen_trials(source, key, saved, layer, paths, scene, cfg, label)
                        for layer, (source, saved) in sources.items()}
            rows = assess(model, scene, cached, cfg, dest/key,
                          scope='test' if final else 'validation', layers=layouts,
                          condition_snr=label, actual=final and label == physical,
                          paths=paths, frozen_rows=previous)
            result[key] = summarize(rows)
            if proof is not None:
                proof['summaries'][key] = hashlib.sha256((dest/key/'summary.json').read_bytes()).hexdigest()
        if physical != 10:
            def photo_by_layout(condition):
                return {r['layout']: r['reliable_side_photo_psnr']
                        for r in result[f'{condition}_at_{physical}'] if r['path'] == 'awgn'}
            matched = photo_by_layout(physical)
            fixed = photo_by_layout(10)
            result[f'photo_gain_{physical}'] = {
                str(layout): matched[layout]-fixed[layout] for layout in layouts}
        json_write(dest/'matrix.json', result)
    if proof is not None:
        json_write(dest/'frozen_prefix.json', proof)
