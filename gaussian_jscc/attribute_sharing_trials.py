"""从同一 q2 残差协同存档依次比较三项接收端改动和一项发送端改动。"""
import argparse
import copy
import hashlib
from pathlib import Path
from statistics import fmean

import torch

from .attribute_sharing_evaluation import (LAYOUTS, PRIMARY, compare_layouts, delivery_summary,
                                           evaluate, read)
from .attribute_sharing_experiment import load_models, restore, train
from .attribute_sharing_refinement import READERS, configure
from .modular_experiment import json_write
from .progressive_attribute_snr_check import endpoint_scene
from .stable_raster import stable_rasterization


STAGES = {'01_increment': ('continued', 'increment'), '02_pair': ('pair',),
          '03_agreement': ('agreement',), '04_route': ('joint', 'route')}
METRICS = ('source_psnr', 'photo_psnr')
CONTRASTS = {'continued': 'start', 'increment': 'continued', 'pair': 'increment',
             'agreement': 'pair', 'route': 'joint'}


def load_state(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['step'] != sum(p['steps'] for p in ck['plan']['schedule']):
        raise ValueError(f'存档尚未完成训练 {path}')
    return ck


def source_run(source):
    spec = read(source/'complete.json')
    if spec['status'] != 'complete' or spec['plan']['version'] != 'q2_residual_sharing_v1':
        raise ValueError('需要完成配对交付验证的 q2 残差协同组')
    models, parent, settings, scales, plan = load_models(Path(spec['plan']['source']))
    ck = load_state(source/'checkpoints/final.pt')
    if ck['plan'] != plan or spec['plan'] != plan:
        raise ValueError('源实验、档位底座或损失设置不一致')
    restore(models, ck['weights'])
    start = models['residual'].eval().requires_grad_(False)
    example = read(source/'evaluation'/plan['scenes'][0]/PRIMARY/'awgn_0.json')
    if example['arms']['residual']['codec_id'] != start.identity():
        raise ValueError('源权重与昨晚的实测模型不一致')
    return models['hold'], start, parent, settings, scales, plan


def stage_of(arm):
    return next(stage for stage, names in STAGES.items() if arm in names)


def select_reader(out):
    # 只读三个训练场景的独立验证视角。测试集、留出场景、无噪声指标均不参与选模。
    scores = {}
    for name in ('start', *READERS):
        stage = stage_of('continued' if name == 'start' else name)
        table = read(out/stage/'validation_summary.json')['means'][name]['awgn']
        scores[name] = fmean(table[k][PRIMARY] for k in METRICS)
    return max(scores, key=scores.get), scores


def build_stage(start, out, stage):
    """接收端各组复用完全相同的训练样本与初始参数。联合组只按验证分数选起点。"""
    joint = stage == '04_route'
    selected, scores = select_reader(out) if joint else ('start', {})
    initial = None
    if selected != 'start':
        ck = load_state(out/stage_of(selected)/'checkpoints/final.pt')
        if ck['plan']['start_codec'] != start.identity():
            raise ValueError('接收端选中存档来自不同的发送端')
        initial = ck['weights'][selected]
    models = {}
    for name in STAGES[stage]:
        reader = ('continued' if selected == 'start' else selected) if joint else name
        model = configure(copy.deepcopy(start), reader, joint=joint, route=name == 'route')
        if initial is not None:
            extra = {k: v for k, v in model.state_dict().items() if k.startswith('tx.routes.')}
            restore({name: model}, {name: {**initial, **extra}})
        models[name] = model
    return models, selected, scores


def aggregate(folder, specs, trials, arms, *, validation):
    """等权汇总场景。保留配对干预、分档代价和各次实际交付的完整账本。"""
    data, actual = {}, {}
    layouts = (PRIMARY,) if validation else LAYOUTS
    for scene in specs:
        root = folder/scene
        data[scene] = {a: {} for a in arms}
        for path in ('awgn', 'finite_noiseless'):
            count = trials if path == 'awgn' else 1
            rows = {l: [read(root/l/f'{path}_{i}.json') for i in range(count)] for l in layouts}
            for i in range(count):
                if len({rows[l][i]['seed'] for l in layouts}) != 1:
                    raise ValueError('跨布局噪声未配对')
                for layout in layouts:
                    row = rows[layout][i]
                    if row['scope'] != ('validation' if validation else 'test'):
                        raise ValueError('相机划分错误')
                    for arm in arms:
                        if row['arms'][arm]['accounting']['total_channel_uses'] != (
                                row['arms']['hold']['accounting']['total_channel_uses']):
                            raise ValueError('同一布局的交付预算发生变化')
            for name in arms:
                rec = data[scene][name][path] = {}
                rec['uses'] = {l: rows[l][0]['arms'][name]['accounting']['total_channel_uses'] for l in layouts}
                for key in METRICS:
                    values = {l: fmean(t['arms'][name]['metrics'][key] for t in rows[l]) for l in layouts}
                    if not validation:
                        values.update(compare_layouts(values))
                    for cohort in ('A_only', 'B_only'):
                        values[cohort] = fmean(t['arms'][name][cohort][key] for t in rows[PRIMARY])
                    rec[key] = values
        if not validation:
            actual[scene] = {arm: delivery_summary([
                read(root/'delivery'/arm/str(i)/'result.json') for i in range(trials)]) for arm in arms}
    means = {}
    for name in arms:
        means[name] = {}
        for path in ('awgn', 'finite_noiseless'):
            per_scene = [data[sc][name][path] for sc in specs]
            means[name][path] = {
                key: {item: fmean(row[key][item] for row in per_scene) for item in per_scene[0][key]}
                for key in METRICS}
    return dict(scenes=data, means=means, actual_A1B2=actual)


def paired_report(out, stage, report, *, validation, selected):
    """跨阶段复用上一个结构的等步数对照。逐次核对噪声、布局、保留组和预算。"""
    comparisons = {}
    sub = 'validation_final' if validation else 'evaluation'
    for name in STAGES[stage]:
        other = CONTRASTS.get(name, selected)
        if not validation and other == 'start':
            # 测试时从原始实验读取起点，避免重发已验证过的组。
            root = Path(read(out/stage/'plan.json')['source_run'])/'evaluation'
            other_name = 'residual'
        else:
            root = out/stage_of('continued' if other == 'start' else other)/sub
            other_name = other
        diffs = {}
        for sc in report['scenes']:
            by_path = {}
            for path in ('awgn', 'finite_noiseless'):
                vals = []
                for f in sorted((out/stage/sub/sc/PRIMARY).glob(path+'_*.json')):
                    a, b = read(f), read(root/sc/PRIMARY/f.name)
                    if (any(a[k] != b[k] for k in ('scope', 'seed', 'tier_sha256', 'pairs'))
                            or a['arms']['hold']['codec_id'] != b['arms']['hold']['codec_id']):
                        raise ValueError('对照样本或底座不一致')
                    x, y = a['arms'][name], b['arms'][other_name]
                    if (x['accounting']['total_channel_uses'] != y['accounting']['total_channel_uses']
                            or [v['view'] for v in x['metrics']['views']] !=
                               [v['view'] for v in y['metrics']['views']]):
                        raise ValueError('对照预算或视角不一致')
                    vals.append({k: {m: x[k][m]-y[k][m] for m in METRICS}
                                 for k in ('metrics', 'A_only', 'B_only')})
                by_path[path] = vals
            diffs[sc] = by_path
        means = {path: {k: {m: fmean(fmean(v[k][m] for v in d[path]) for d in diffs.values())
                             for m in METRICS} for k in ('metrics', 'A_only', 'B_only')}
                 for path in ('awgn', 'finite_noiseless')}
        comparisons[name] = dict(reference=other, means=means, by_scene=diffs)
        print(stage, sub, name, 'vs', other, means['awgn'], flush=True)
    return comparisons


def run_stage(source, out, stage, *, test=False):
    target = out/stage
    target.mkdir(exist_ok=True, parents=True)
    hold, start, parent, settings, scales, base = source_run(source)
    selected_models, selected, scores = build_stage(start, out, stage)
    joint = stage == '04_route'
    models = dict(hold=hold, **selected_models)
    spec = dict(version='q2_cooperation_v1', stage=stage, source_run=str(source),
                source_sha256=hashlib.sha256((source/'checkpoints/final.pt').read_bytes()).hexdigest(),
                start_codec=start.identity(), initial=selected, validation_scores=scores,
                trainable='sharing tx+rx' if joint else 'sharing rx', training_draw_offset=20000 if joint else 10000,
                parameters={n: sum(p.numel() for p in m.parameters() if p.requires_grad)
                            for n, m in selected_models.items()}, arms=list(selected_models),
                validation_selection='mean source/photo PSNR at 10 dB, A1B2, equal training scenes',
                **{k:base[k] for k in ('scenes', 'schedule', 'objective', 'trials', 'views', 'seed', 'snr', 'side')})
    plan_path = target/'plan.json'
    if plan_path.exists() and read(plan_path) != spec:
        raise ValueError('计划与原目录不同，请核对实验起点')
    json_write(plan_path, spec)
    for model in models.values():
        model.cuda()
    print(stage, 'test' if test else 'train', spec, flush=True)
    with stable_rasterization(parent['render_stability']['bin_budget_bytes']):
        if test:
            ck = load_state(target/'checkpoints/final.pt')
            if ck['plan'] != spec:
                raise ValueError('测试检查点与训练计划不一致')
            restore(models, ck['weights'])
            for item in parent['selected_scenes']:
                scene = endpoint_scene(item, parent, hold, target, stream_images=True)
                evaluate(models, scene, settings, target/'evaluation', reuse_hold=source)
                del scene
            names = [item['name'] for item in parent['selected_scenes']]
            report = aggregate(target/'evaluation', names, settings.trials, list(selected_models), validation=False)
        else:
            scenes = [endpoint_scene(s, parent, hold, target, stream_images=True)
                      for s in parent['selected_scenes'] if s['role'] == 'train']
            train(models, scenes, settings, scales, parent, spec, target, (target/'checkpoints/latest.pt').exists())
            if not joint and any(not torch.equal(w.cpu(), start.tx.state_dict()[k])
                                 for model in selected_models.values() for k, w in model.tx.state_dict().items()):
                raise RuntimeError('接收端实验改变了发送端')
            if stage == '01_increment':
                models['start'] = start.cuda()
            for scene in scenes:
                evaluate(models, scene, settings, target/'validation_final', validation=True,
                         validation_trials=settings.trials)
            report = aggregate(target/'validation_final', base['scenes'], settings.trials,
                               list(models)[1:], validation=True)
    report['paired'] = paired_report(out, stage, report, validation=not test, selected=selected)
    json_write(target/('summary.json' if test else 'validation_summary.json'), report)
    if test:
        json_write(target/'complete.json', dict(status='complete', plan=spec))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    source, out = args.source_run.resolve(), args.out.resolve()
    if source.is_relative_to(out) or out.is_relative_to(source):
        parser.error('实验目录必须与起点分离')
    run_stage(source, out, args.stage, test=args.test)


if __name__ == '__main__':
    main()
