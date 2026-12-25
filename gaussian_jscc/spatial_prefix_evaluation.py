"""用相同的坐标 JSCC、布局和噪声，对照同阶段的两套三档属性收发器。"""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

import torch

from .attribute_neighborhood import MESSAGE_WIDTHS
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, specs_for, start
from .context_wire_calibration import Transmission
from .context_wire_experiment import METRICS, receive, tiers
from .displacement_evaluation import reference_views, restore_context
from .displacement_experiment import base_args
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import load, read, write
from .progressive_attribute_channel import state_digest
from .progressive_attribute_experiment import _same_q1_inputs, surface_protocol
from .tier_messages import MODE as TIER_HEADS
from .value_experiment import codec


def matched_semantic_backbones(base, new):
    """Only the semantic aggregation and the two independently trained weights may differ."""
    a, b = base['plan'], new['plan']
    left, right = a['semantic_slot'], b['semantic_slot']
    if (a['channel'] != b['channel'] or left['config'].get('context_attention')
            or right['config'] != dict(left['config'], context_attention=True)):
        return False
    for saved, slot in ((base, left), (new, right)):
        actual = {k.removeprefix('semantic.'): v for k, v in saved['state'].items() if k.startswith('semantic.')}
        if not actual or state_digest(actual) != slot['state_sha256']:
            raise ValueError('信道训练结束时的语义参数与对应起点不一致')
    # Keep the usual checks for scene fingerprints, camera splits, schedule and seeds.
    comparable = dict(right, **{k: left[k] for k in ('config', 'sha256', 'state_sha256')})
    return _same_q1_inputs(a, dict(b, semantic_slot=comparable))


def channel_pair(baseline, trial, records, device):
    base, new = load(baseline), load(trial)
    a, b = base['plan'], new['plan']
    if b['channel'].get('directional_protection'):
        from .directional_supervision import OBJECTIVE, WIRE_TARGET
        expected = dict(a['channel'], directional_protection=True)
        version = 'directional_coupling_v1'
        bootstrap = a['bootstrap_objective']
        if b['channel'].get('sensitive_subspace'):
            from . import subspace_training
            expected['sensitive_subspace'] = True
            version = subspace_training.VERSION
            OBJECTIVE = subspace_training.OBJECTIVE
            bootstrap += OBJECTIVE
        if b['channel'].get('block_directional_power'):
            expected['block_directional_power'] = True
            version = 'directional_block_coupling_v1'
        if (a['channel'].get('spatial_variant') != 'split' or 'directional_protection' in a['channel']
                or b.get('directional_protection', {}).get('version') != version or b['channel'] != expected
                or not _same_q1_inputs(a, b) or b['settings']['snr'] != 10.
                or b['schedule'] != a['schedule'][:2] or b['trained_rates'] != [0, 8]
                or b['wire_repair'] != dict(a['wire_repair'], auxiliary=WIRE_TARGET)
                or b['objective'] != a['objective'] + OBJECTIVE
                or b['bootstrap_objective'] != bootstrap
                or any(a.get(k) != b.get(k) for k in ('spatial_content', 'attribute_context', 'local_response',
                                                       'render_stability'))):
            raise ValueError('方向保护需要同一语义底座、数据、训练轮换和双分支 q1 末步对照')
        return {key: restore_context(saved, records, device, through=1)
                for key, saved in [('baseline', base), ('spatial', new)]}
    options = [dict(spatial_prefix=True), dict(spatial_content=True)]
    options.extend(dict(message_mode=m) for m in MESSAGE_WIDTHS if m not in ('scalar12', TIER_HEADS))
    grouped = b['channel'].get('message_mode') == TIER_HEADS
    changed = ('spatial_prefix', 'spatial_content', 'message_mode', 'spatial_variant')
    attention = b['semantic_slot'].get('config', {}).get('context_attention', False)
    variant = b['channel'].get('spatial_variant')
    if 'surface_consistency' in b:
        # 只比较同阶段双分支，避免把空间结构的变化计入几何监督收益。
        changed = ('spatial_prefix', 'message_mode')
        matched = (variant == 'split' and not attention and b['channel'].get('spatial_content')
                   and a['channel'] == b['channel'] and a.get('spatial_content') == b.get('spatial_content')
                   and b['surface_consistency'] == surface_protocol()
                   and all(k not in b for k in ('wire_recalibration', 'noise_render_feedback', 'render_contrast'))
                   and b['schedule'][-1]['stage'] == 3 and _same_q1_inputs(a, b))
    elif 'render_contrast' in b:
        changed = ('spatial_prefix', 'message_mode', 'spatial_variant')
        matched = (not attention and b['channel'].get('spatial_content') and a['channel'] == b['channel']
                   and b['render_contrast'].get('side') in ('tx', 'rx', 'tx_multi')
                   and a.get('spatial_content') == b.get('spatial_content') and _same_q1_inputs(a, b)
                   and all(k not in b for k in ('surface_consistency', 'wire_recalibration', 'noise_render_feedback')))
    elif variant in ('noise', 'split'):
        changed = ('spatial_prefix', 'message_mode', 'spatial_variant')
        matched = (not attention and 'noise_render_feedback' not in b and 'wire_recalibration' not in b
                   and b['channel'] == dict(a['channel'], spatial_content=True, spatial_variant=variant)
                   and _same_q1_inputs(a, b))
    elif 'wire_recalibration' in b:
        changed = ('spatial_prefix', 'message_mode')
        matched = (b['channel'].get('spatial_content') and a['channel'] == b['channel']
                   and a.get('spatial_content') == b.get('spatial_content')
                   and 'noise_render_feedback' not in b and _same_q1_inputs(a, b))
        for t in ('2', '3'):
            cal = new['progress']['wire_calibration'][t]
            if cal.get('after_bootstrap_step') != b['wire_recalibration']['after_bootstrap_step']:
                raise ValueError('缺少增强段重校准记录')
    elif 'noise_render_feedback' in b:
        changed = ('spatial_prefix', 'message_mode')
        matched = (not attention and not grouped and b['channel'] == dict(a['channel'], spatial_content=True)
                   and _same_q1_inputs(a, b))
    elif grouped:
        # 可直接与内部交互组配对，或使用两台服务器共同的原版参照。
        changed = ('spatial_prefix', 'message_mode')
        matched = (not attention and b['channel'] == dict(a['channel'], spatial_content=True,
                                                          message_mode=TIER_HEADS)
                   and _same_q1_inputs(a, b) and b.get('attribute_messages', {}).get('heads') == 4)
    elif attention:
        matched = matched_semantic_backbones(base, new)
    else:
        matched = (any(b['channel'] == {**a['channel'], **option} for option in options)
                   and _same_q1_inputs(a, b))
    if ('noise_render_feedback' in a or 'wire_recalibration' in a or 'render_contrast' in a
            or 'surface_consistency' in a or any(k in a['channel'] for k in changed)
            or not matched or a['settings']['snr'] != 10.
            or any(a.get(k) != b.get(k) for k in ('schedule', 'wire_repair', 'attribute_context',
                    'local_response', 'render_stability', 'objective', 'bootstrap_objective'))):
        raise ValueError('对照需匹配训练计划、语义配置和指定的结构变化')
    models = {key: restore_context(saved, records, device, through=3)
              for key, saved in [('baseline', base), ('spatial', new)]}
    if attention:
        return models
    frozen = ('semantic.',)
    if b['channel'].get('spatial_prefix') or 'wire_recalibration' in b:
        frozen += ('encoders.0.', 'decoders.0.', 'attribute_context.0.', 'wire_repair.layers.0.')
    if len({state_digest({k: v for k, v in s['state'].items() if k.startswith(frozen)})
            for s in (base, new)}) != 1:
        raise ValueError('对照的语义或 q1 权重发生漂移')
    return models


def summarize(rows):
    result = {}
    for arm in ('baseline', 'spatial'):
        stats = {path: {k: mean(r[arm][path][k] for r in rows) for k in METRICS}
                 for path in ('finite_attribute', 'awgn')}
        stats['noise_mse'] = {k: stats['awgn'][k]-stats['finite_attribute'][k]
                              for k in ('source_mse', 'photo_mse')}
        result[arm] = stats
    result['paired_change'] = {path: {k: v-result['baseline'][path][k] for k, v in scores.items()}
                               for path, scores in result['spatial'].items()}
    result.update(uses=rows[0]['uses'], fields=rows[0]['fields'], trials=len(rows))
    return result


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    if args.device == 'cuda' and args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    # 按原身份恢复量程、坐标和块增益，两个待比模型均重新编码各自的属性及增益。
    args.phase = 'check'
    model, _, records, config, objective, geometry = codec(args, SCENES)
    models = channel_pair(args.baseline, args.trial, records, args.device)
    cfg = models['spatial'].layer_config
    variant = 'spatial_prefix' if cfg.spatial_prefix else 'spatial_content'
    if cfg.spatial_variant != 'base':
        variant = 'spatial_' + cfg.spatial_variant
    if cfg.directional_protection:
        variant = 'directional_block_q1' if cfg.block_directional_power else 'directional_q1'
        if cfg.sensitive_subspace:
            protection = load(args.trial)['plan']['directional_protection']
            variant = 'sensitive_subspace_head_q1' if protection.get('head_only') else 'sensitive_subspace_q1'
    if cfg.message_mode != 'scalar12':
        variant = 'attribute_messages_' + cfg.message_mode
    if models['spatial'].cfg.context_attention:
        variant = 'semantic_context_attention'
    protocol = load(args.trial)['plan'] if variant in ('spatial_content', 'spatial_split') else {}
    if 'surface_consistency' in protocol:
        variant = 'spatial_split_g2'
    feedback = protocol.get('noise_render_feedback')
    contrast = protocol.get('render_contrast')
    if contrast:
        variant = 'render_contrast_' + contrast['side']
    recalibration = protocol.get('wire_recalibration')
    if feedback:
        variant = 'noise_render_feedback'
    if recalibration:
        variant = 'wire_recalibration'
    plan = dict(version=variant+'_paired_v1',
                geometry=geometry, batch=args.batch,
                attributes={k: v.identity() for k, v in models.items()}, trials=3, snr_db=10.,
                layouts=['q1'] if cfg.directional_protection else ['q1', 'q2', 'q3', 'b80'],
                test_views={k: v['test_view_names'] for k, v in records.items()},
                finite_attribute='clean attribute symbols with the same received JSCC coordinates and gains',
                cost='actual complex channel uses in each transmission, public tier order and block lengths')
    if 'surface_consistency' in protocol:
        plan['surface_consistency'] = protocol['surface_consistency']
    if feedback:
        plan.update(noise_render_feedback=feedback,
                    same_spatial_architecture=models['baseline'].layer_config.spatial_content)
    if recalibration:
        plan['wire_recalibration'] = recalibration
    if contrast:
        plan['render_contrast'] = contrast
    if cfg.spatial_variant != 'base' or cfg.message_mode == TIER_HEADS or feedback or recalibration or contrast:
        plan['baseline_channel'] = models['baseline'].layer_config.to_dict()
    start(args, plan)
    results = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        specs = specs_for(scene, 'test', config, plan['trials'])
        measure = reference_views(scene, specs[0], args.device, objective=objective, only_spec=True)
        results[scene.name] = {}
        for layout in plan['layouts']:
            q = tiers(scene, layout, args.reference)
            fields = AllocationUses(scene, q, 3).fields
            directory = args.out/scene.name/layout
            directory.mkdir(parents=True, exist_ok=True)
            rows = []
            digest = tier_hash(q)
            for index, spec in enumerate(specs):
                path = directory/f'{index}.json'
                meta = dict(scene=scene.name, layout=layout, tier_sha256=digest, draw=spec.draw,
                            views=list(spec.views), fields=fields, uses=sum(fields.values()))
                row = read(path) if path.exists() else dict(meta)
                if any(row[k] != v for k, v in meta.items()):
                    raise ValueError('续测时档位、计费、视角或噪声发生变化')
                rows.append(row)
            for key, attr in models.items():
                if all(key in row for row in rows):
                    continue
                tx = Transmission(attr, scene, q, config.attribute_batch, args.batch)
                for index, row in enumerate(rows):
                    if key in row:
                        continue
                    packet, rx = receive(model, attr, scene, tx, row['draw'], fields)
                    clean = decoded_scene(attr, tx.clean, replace(rx, power=0.), args.batch)
                    row[key] = dict(finite_attribute=measure(clean))
                    del clean
                    row[key]['awgn'] = measure(decoded_scene(attr, packet, rx, args.batch))
                    write(directory/f'{index}.json', row)
                    del packet, rx
                del tx
            if (cfg.spatial_prefix or recalibration) and layout == 'q1' and any(abs(r['baseline'][p][k]-r['spatial'][p][k]) > 1.e-5
                                      for r in rows for p in ('awgn', 'finite_attribute') for k in METRICS):
                raise RuntimeError('q1 同包检查未通过')
            summary = summarize(rows)
            results[scene.name][layout] = summary
            print(scene.name, layout, summary['paired_change'], flush=True)
            write(args.out/'progress.json', results)
        del measure
    if set(results) != set(SCENES):
        raise ValueError('缺少联合链路测试场景')
    write(args.out/'complete.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'reference', 'baseline', 'trial'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--batch', type=int, default=192)
    parser.add_argument('--memory-fraction', type=float)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
