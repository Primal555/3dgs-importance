"""Condition-balanced, sequential private128 channel refinement."""
from copy import copy
import random

from .modular_experiment import json_write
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


def stage_evaluation(model, scene, settings, dest, layouts, *, final=False):
    cached = cache_scene(model, scene)['batches']
    cfg = copy(settings)
    result = {}
    for physical in (10, 5, 15):
        cfg.snr = physical
        for label in ((10,) if physical == 10 else (physical, 10)):
            key = f'{label}_at_{physical}'
            rows = assess(model, scene, cached, cfg, dest/key,
                          scope='test' if final else 'validation', layers=layouts,
                          condition_snr=label, actual=final and label == physical,
                          paths=('finite_noiseless', 'awgn') if physical == 10 else ('awgn',))
            result[key] = summarize(rows)
        if physical != 10:
            def photo_by_layout(condition):
                return {r['layout']: r['reliable_side_photo_psnr']
                        for r in result[f'{condition}_at_{physical}'] if r['path'] == 'awgn'}
            matched = photo_by_layout(physical)
            fixed = photo_by_layout(10)
            result[f'photo_gain_{physical}'] = {
                str(layout): matched[layout]-fixed[layout] for layout in layouts}
        json_write(dest/'matrix.json', result)
