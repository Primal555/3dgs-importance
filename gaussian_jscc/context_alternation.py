"""Post-training schedule and parameter ownership for the retained-point codec."""
from collections import Counter
import json
import math

from .attribute_context_layout import context_visits


def phase_visits(lane, noisy, finite, interval):
    """One entry per local scene update: layout, finite path, highest sampled tier."""
    if lane == 'joint':
        counts = Counter()
        result = []
        for i in range((noisy + finite)//2):
            clean = (i+1) % (interval+1) == 0
            layout = (1, 2, 3, 'mixed')[counts[clean] % 4]
            counts[clean] += 1
            result.append((layout, clean, 3 if layout == 'mixed' else layout))
        return result
    if lane == 'mixed':
        return [('mixed', (i+1) % (interval+1) == 0, 3) for i in range((noisy+finite)//4)]
    tier = int(lane[1:])
    return [('mixed' if mixed else tier, clean, tier)
            for clean, mixed in context_visits(noisy//8, finite//8)]


def configure_plan(plan, parent, saved, noisy, finite, scenes, *, mixed_finish=False):
    interval = plan['finite_noiseless_every']
    if not interval or noisy % 8 or finite % 8 or finite*interval != noisy:
        raise ValueError('context alternation requires complete balanced rotations')
    weights = saved['progress']['wire_calibration']
    plan['wire_weights'] = {str(i): weights[str(i)]['weight'] for i in (1, 2, 3)}
    if not all(math.isfinite(w) and w > 0 for w in plan['wire_weights'].values()):
        raise ValueError('invalid inherited wire supervision weights')
    phases = plan['alternating_schedule']
    if phases[-1]['lane'] != 'mixed' or phases[-2]['lane'] != 'q3':
        raise ValueError('expected two complete alternating passes followed by the optional mixed phase')
    if not mixed_finish:
        phases.pop()
    end = awgn = clean = 0
    for phase in phases:
        visits = phase_visits(phase['lane'], noisy, finite, interval)
        n = sum(is_clean for _, is_clean, _ in visits)
        phase['start_step'] = end
        end += len(visits)*scenes
        phase['end_step'] = end
        phase.pop('reference_step')
        awgn += len(visits)-n
        clean += n
    plan.update(version='progressive_attribute_context_alternating_v1',
                total_updates=end, steps_per_scene=end//scenes, awgn_steps_per_scene=awgn,
                refinement_awgn_steps_per_scene=awgn-noisy, finite_noiseless_steps_per_scene=clean,
                render_stability=parent['render_stability'], wire_repair=parent['wire_repair'],
                attribute_context=parent['attribute_context'],
                primary_test_step=phases[-2 if mixed_finish else -1]['end_step'],
                mixed_layout='retained Morton blocks, q0 holes and crossed tiers capped at the active stage',
                trainable='joint: semantic decoder and active increments including wire and attribute context; '
                          'refinement: current increment; mixed finish: existing attribute receivers only',
                sampling='per-scene uniform and retained layouts; separate camera cycles; continuous channel RNG')
    if not mixed_finish:
        plan['optimizer'] = 'persistent separate Adam states for joint, q1, q2 and q3'
        plan['trainable'] = ('joint: semantic decoder and active increments including wire and attribute context; '
                             'refinement: current increment')
        plan['mixed_training'] = 'interleaved in joint and each capped refinement'
    plan['objective'] += ' + mean calibrated active wire losses on noisy channel updates'
    plan['attribute_supervision']['semantic_anchor_path'] = 'joint finite steps, on the transmitted support'
    plan['clean_photo_supervision']['layout'] = 'full source point set on every joint camera batch'


def use_mixed_finish(requested, resume, out):
    """Keep a saved schedule identical when resuming a pre-change run."""
    if requested or not resume:
        return requested
    previous = json.loads((out/'plan.json').read_text(encoding='utf8'))
    return previous['alternating_schedule'][-1]['lane'] == 'mixed'


def select_parameters(model, lane, layout):
    model.requires_grad_(False)
    model.train()
    joint = lane == 'joint'
    model.semantic.semantic_encoder.eval()
    model.semantic.semantic_decoder.train(joint).requires_grad_(joint)
    model.neighbor.eval()
    if lane == 'mixed':
        model.active_stage = None
        for context in model.attribute_context:
            context.receiver.requires_grad_(True)
        return
    focus = layout if joint else int(lane[1:])
    model.active_stage = (1, 2, 3) if focus == 'mixed' else focus
    for tier, modules in enumerate(zip(model.encoders, model.decoders,
                                       model.wire_repair.layers, model.attribute_context), 1):
        enabled = focus == 'mixed' or tier == focus
        for module in modules:
            module.train(enabled).requires_grad_(enabled)


def source_endpoint(run, saved):
    """The frozen final checkpoint is available while the independent test sweep is running."""
    plan = saved['plan']
    progress = saved['progress']
    if (progress['phase_index'] != len(plan['schedule']) or progress['phase_step'] != 0
            or saved['optimizer'] is not None or progress['step'] != plan['total_updates']):
        raise ValueError('expected the saved end of all three channel layers')
    reference = next(s for s in plan['selected_scenes'] if s['role'] == 'train')
    summary = json.loads((run/'evaluation/layer_03'/reference['name']/'summary.json').read_text())
    identities = {r['codec_id'] for r in summary['rows']}
    if len(identities) != 1:
        raise ValueError('inconsistent final layer identity')
    return dict(status='complete', step=progress['step'], rates=plan['channel']['rates'],
                codec_id=identities.pop())
