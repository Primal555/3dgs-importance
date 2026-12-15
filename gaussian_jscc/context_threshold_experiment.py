"""校准增益后学习升级门槛。训练只使用源数据和训练相机，推理不读取目标照片。"""
from pathlib import Path
import random
import time

import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_budget_experiment import evaluate, read
from .context_curve_experiment import (SCENES, arguments, bundle, make_policy, measure_point,
                                       point_report, specs_for, start)
from .context_keep import original_order
from .context_search_experiment import baseline
from .context_threshold import MODES, describe, fit, predict
from .displacement_evaluation import reference_views
from .online_geometry_scene import sources
from .online_geometry_training import Visit, digest, load, write

VERSION = 'context_threshold_v1'
ANCHORS = [50, 60, 80, 100]
TRAIN = SCENES[:2]


def compare(plan, ref, *, calibrated):
    fields = ['endpoint', 'coordinate_sha256', 'snapshot_sha256', 'policy_sha256', 'snr_db',
              'batch', 'gaps', 'cost', 'objective', 'reference']
    if calibrated:
        fields.extend(['gain_sha256', 'gain_mode'])
    if (any(plan[k] != ref[k] for k in fields)
            or any(v != ref['ply_sha256'].get(k) for k, v in plan['ply_sha256'].items() if k in TRAIN)):
        raise ValueError('属性端点、增益、预算协议、点云或评分器不匹配')


def candidates(path, plan):
    """旧训练相机搜索仅提供候选位置。所有场景共用同一组选择，失真全部重新测量。"""
    old = read(path/'plan.json')
    if old['version'] != 'context_search_v1' or set(old['scenes']) != set(TRAIN):
        raise ValueError('训练场景或搜索版本不同')
    compare(plan, old, calibrated=False)
    base = plan['gaps']
    choices = [base]
    prior = {}
    for name in TRAIN:
        prior[name] = {}
        for key in ('b60', 'b80'):
            records = read(path/name/key/'history.json')
            steps = [v for v in records if v['stage'] == 'A']
            if [v['round'] for v in steps] != list(range(1, old['rounds']+1)):
                raise ValueError('未找到完整的门槛搜索记录')
            gap = steps[-1]['selected']
            if gap not in choices:
                choices.append(gap)
            prior[name][key] = choices.index(gap)
    # 增益校准后需要覆盖更多保留点、更多 q2 和更少 q3 的取值。
    a, b = base
    for gap in ([a+1., b+.6], [a+.6, b+1.2], [a+.1, b+1.4], [0., b+1.4]):
        if gap not in choices:
            choices.append(gap)
    return choices, prior


def training(scene, seed, views, draws):
    index = TRAIN.index(scene.name)
    names = random.Random(seed+index).sample(scene.record['train_view_names'], views)
    other = set(scene.record['validation_view_names']+scene.record['test_view_names'])
    if len(set(names)) != views or other.intersection(names):
        raise ValueError('训练与评估视角有重叠')
    return [Visit(scene.name, 0, scene.blocks, 0, 1600000000+index*1000000+8192*i, 10., tuple(names))
            for i in range(draws)]


def train(args, model, attr, net, records, config, objective, plan):
    if args.old_search is None or args.views < 1 or not 2 <= args.draws <= 32:
        raise ValueError('需要训练候选、训练视角和配对试次')
    choices, prior = candidates(args.old_search, plan)
    plan.update(version=VERSION, scenes=list(TRAIN), seed=args.seed, anchors=ANCHORS, choices=choices,
                prior=prior, views=args.views, draws=args.draws, old_plan=digest(args.old_search/'plan.json'),
                features=['mean_opacity', 'radius_fraction', 'neighbor_cosine_01'],
                target='log relative to frozen allocation distortion on identical training draws')
    start(args, plan)
    features, loss = [], []
    for scene in sources(args.manifest, args.root, records):
        policy, ref, _ = make_policy(scene, attr, net, config, plan)
        feature = describe(scene, policy.data)
        features.append(feature)
        specs = training(scene, args.seed, args.views, args.draws)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
        print('training', scene.name, feature.tolist(), 'C_ref', ref, 'choices', len(choices), flush=True)
        report = dict(feature=feature.tolist(), ref=ref, views=list(specs[0].views),
                      draws=[s.draw for s in specs], points={})
        root = args.out/scene.name
        for percent in (80, 60, 100, 50):
            cap = ref*percent//100
            rows = report['points'][str(percent)] = []
            for i, gap in enumerate(choices):
                folder = root/f'b{percent}'/f'candidate_{i}'
                folder.mkdir(parents=True, exist_ok=True)
                layout = policy.allocate(gap, cap)
                trials = evaluate(model, attr, scene, layout, cap, specs, config, objective, measure, folder)
                rows.append(point_report(trials, ref))
                write(root/'progress.json', report)
            print('train point', scene.name, percent, 'D', [round(r['distortion'], 7) for r in rows],
                  flush=True)
        loss.append([[r['distortion'] for r in report['points'][str(p)]] for p in ANCHORS])
        del policy, measure
    fitted = fit(torch.stack(features), ANCHORS, choices, torch.tensor(loss, dtype=torch.double))
    torch.save(dict(plan=plan, model=fitted), args.out/'policy.tmp')
    (args.out/'policy.tmp').replace(args.out/'policy.pt')
    write(args.out/'complete.json', dict(features=[x.tolist() for x in features], train_loss=loss))
    print('trained', args.out, flush=True)


def selection(checkpoint, name, feature, percent):
    actions = {'frozen': dict(index=0, gaps=checkpoint['plan']['gaps'])}
    for mode in MODES:
        actions[mode] = predict(checkpoint['model'], feature, percent, mode)
    i = checkpoint['plan']['prior'].get(name, {}).get('b'+str(percent))
    if i is not None:
        actions['old_search'] = dict(index=i, gaps=checkpoint['plan']['choices'][i])
    return actions

def assess(args, model, attr, net, records, config, objective, plan):
    if (args.policy is None or len(set(args.percent)) != len(args.percent)
            or not ANCHORS[0] <= min(args.percent) <= max(args.percent) <= ANCHORS[-1]
            or ('drjohnson' in records and args.split != 'test')):
        raise ValueError('评估需要已冻结策略、正确预算和场景拆分')
    checkpoint = load(args.policy)
    fitted = checkpoint['plan']
    if fitted['version'] != VERSION or fitted['scenes'] != list(TRAIN):
        raise ValueError('训练场景或模型版本不同')
    compare(plan, fitted, calibrated=True)
    if args.curve:
        curve = read(args.curve/'plan.json')
        compare(plan, curve, calibrated=True)
        if (curve['version'] != 'context_curve_v1' or curve['split'] != args.split
                or curve['trials'] != args.trials or not set(args.percent).issubset(curve['percent'])
                or any(curve['ply_sha256'][k] != v for k, v in plan['ply_sha256'].items())):
            raise ValueError('复用曲线需要相同的场景、预算、相机和信道试次')
    plan.update(version=VERSION+'_eval', scenes=args.scenes, percent=args.percent, split=args.split,
                threshold_sha256=digest(args.policy), curve_plan=digest(args.curve/'plan.json') if args.curve else None)
    start(args, plan)
    results = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        policy, ref, _ = make_policy(scene, attr, net, config, plan)
        feature = describe(scene, policy.data)
        actions = {p: selection(checkpoint, scene.name, feature, p) for p in args.percent}
        root = args.out/scene.name
        root.mkdir(parents=True, exist_ok=True)
        write(root/'actions.json', dict(source_features=feature.tolist(), actions=actions))
        specs = specs_for(scene, args.split, config, args.trials)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)

        def run_layout(path, layout, cap):
            return measure_point(path, model, attr, scene, layout, cap, ref, specs, config, objective,
                                 measure, policy.data)

        all_q2 = policy.data.valid.long()*2
        if args.curve:
            base = args.curve/scene.name/'q2'
            if not (base/'summary.json').is_file():
                raise ValueError('缺少完整的全 q2 配对基线')
            # 只读复用。防止缺失试次时误写入原曲线目录。
            rows = [read(base/f'{i}.json') for i in range(len(specs))]
            identity = tier_hash(original_order(scene, all_q2))
            for item, spec in zip(rows, specs):
                if (item['tier_sha256'] != identity or item['snr_db'] != spec.snr or item['draw'] != spec.draw
                        or [v['name'] for v in item['received']['views']] != list(spec.views)):
                    raise ValueError('全 q2 对照的档位、相机或噪声不同')
            q2 = point_report(rows, ref)
        else:
            q2 = run_layout(root/'q2', all_q2, ref)
        if q2['uses'] != ref:
            raise ValueError('全 q2 实发成本与参考值不匹配')
        report = results[scene.name] = dict(q2=q2)
        for percent, choices in actions.items():
            key = 'b'+str(percent)
            cap = ref*percent//100
            points = report[key] = {}
            cache = {q2['tier_sha256']: q2}
            seen = {}
            for mode, action in choices.items():
                idx = action['index']
                if idx not in seen:
                    layout = policy.allocate(action['gaps'], cap)
                    identity = tier_hash(original_order(scene, layout))
                    if identity not in cache:
                        if args.curve and mode == 'frozen':
                            cache[identity] = baseline(args.curve, scene, percent, layout, ref, specs)
                        else:
                            cache[identity] = run_layout(root/key/mode, layout, cap)
                    seen[idx] = cache[identity]
                item = points[mode] = seen[idx]
                if item['uses'] > cap:
                    raise ValueError('分配超出同预算上限')
                print('assessment', scene.name, key, mode, idx, item['uses'], item['source_psnr'],
                      item['photo_psnr'], item['distortion'], flush=True)
                write(root/'progress.json', report)
        write(root/'complete.json', report)
        del policy, measure
    write(args.out/'complete.json', dict(results=results))
    print('complete', args.out, flush=True)


@torch.no_grad()
def run(args):
    if args.gain_checkpoint is None or len(args.scenes) != len(set(args.scenes)):
        raise ValueError('需要已校准增益和互异的场景')
    if args.phase == 'fit' and (args.scenes != list(TRAIN) or args.curve or args.policy):
        raise ValueError('门槛拟合只使用两个训练场景和训练视角')
    fn = train if args.phase == 'fit' else assess
    begin = time.monotonic()
    fn(args, *bundle(args, args.scenes))
    print('seconds', time.monotonic()-begin, flush=True)


def main():
    parser = arguments()
    parser.add_argument('phase', choices=['fit', 'evaluate'])
    parser.add_argument('--old-search', type=Path)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--views', type=int, default=24)
    parser.add_argument('--draws', type=int, default=2)
    parser.add_argument('--seed', type=int, default=7187)
    parser.add_argument('--scenes', choices=SCENES, nargs='+', default=list(TRAIN))
    parser.add_argument('--curve', type=Path)
    parser.add_argument('--percent', nargs='+', type=int, default=[70, 90, 60, 80, 100])
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
