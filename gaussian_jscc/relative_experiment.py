"""冻结已选中心与属性端点，在线训练高五层的互补位移 JSCC，继续整场景渲染微调。"""
from dataclasses import asdict, replace
import math
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_center_transfer import layouts
from .context_curve_experiment import SCENES, arguments, specs_for, start
from .context_threshold_experiment import compare
from .displacement_evaluation import real_cost, reference_views
from .online_geometry_scene import BLOCK, decoded_scene, layout, sources
from .online_geometry_training import append, backward_render, digest, load, read, visit, write
from .progressive_allocation_codec import allocated_packet, checked_tiers
from .relative_channel import CANDIDATES, RANGE_COUNT, RelativeChannel
from .relative_impact import prepare
from .relative_local import initial_grid
from .relative_optimization import clip_gradients, make_optimizer, set_base_lr, step_and_measure

LAYOUTS = ('q1', 'q2', 'q3', 'mixed')
DB = (5., 7.25, 10., 15.)
TAIL_WEIGHT = .01


def sample(scene, spec, key):
    """窗口保持原 Morton 块的边界。窗口内直接以 Morton 行号作为输入行号。"""
    sl = slice(spec.start*BLOCK, (spec.start+spec.blocks)*BLOCK)
    grid = scene.grid[sl]
    view = replace(scene, raw=scene.raw[sl], grid=grid, order=np.arange(len(grid)))
    if key == 'mixed':
        _, q = layout(scene, spec.start, spec.blocks, spec.layout)
        labels = q.flatten()[:len(grid)]
    else:
        labels = torch.full((len(grid),), int(key[1:]), dtype=torch.long)
    return view, labels


def schedule(scenes, config, i, steps):
    phase = 'codec' if i < steps else 'render'
    local = i if i < steps else i-steps
    scene = scenes[local % len(scenes)]
    key = LAYOUTS[(local//len(scenes)) % len(LAYOUTS)]
    return scene, key, visit(scene, phase, 50000+i, config)


def grid_windows(scenes, config, steps, count):
    for i in range(count):
        scene, key, spec = schedule(scenes, config, i, steps)
        part, q = sample(scene, spec, key)
        yield part.grid, q


def offset_loss(tree, span):
    """先沿真实路径累加带正负号的误差，再按每个叶子在场景中的位移监督。"""
    error = (tree.project(tree.recovered-tree.target)*span).square().sum(1)
    worst = error.topk(max(1, len(error)//100)).values.mean()
    avg = error.mean()
    scale = (span/65535.).square().sum().clamp_min(1.e-20)
    loss = torch.log1p((avg+TAIL_WEIGHT*worst)/scale)
    n = sum(tree.lengths[:3])
    with torch.no_grad():
        upper = tree.recovered.detach()-tree.target
        upper[:n] = 0.
        high = (tree.project(upper)*span).square().sum(1).mean()
    return loss, dict(relative_rmse=avg.detach().sqrt().item(), high_rmse=high.sqrt().item(),
                      tail_mse=worst.detach().item(), relative_loss=loss.detach().item())


def link(model, scene, packet, spec):
    return model(packet.points, packet.counts, scene.geom, packet.gains, spec.snr, spec.draw,
                 gain_counts=packet.gain_counts(), return_tree=True)


def ledger(packet, rx, expected):
    fields = real_cost(packet, rx)
    if fields != expected:
        raise ValueError('实发账本和冻结布局对应的预算不一致')
    return dict(fields=fields, uses=sum(fields.values()))


def train_step(model, attr, config, scene, spec, key, opt, views=None):
    model.relative_tail.zero_grad(set_to_none=True)
    part, q = sample(scene, spec, key)
    p, _ = allocated_packet(part, attr, q, 3, spec.snr, spec.draw, config.attribute_batch)
    rx, tree = link(model, part, p, spec)
    loss, row = offset_loss(tree, scene.geom.span.to(rx.unit))
    row.update(ledger(p, rx, AllocationUses(part, q, 3).fields))
    if views is None:
        loss.backward()
    else:
        if spec.start or spec.blocks != scene.blocks or not spec.views:
            raise ValueError('渲染更新必须覆盖整场景')
        loss = backward_render(attr, scene, spec, config, views, p, rx, loss, row)
    if not torch.isfinite(loss):
        raise FloatingPointError('位移目标非有限')
    net = model.relative_tail
    norm = clip_gradients(net, opt, row)
    tx = torch.stack([level.phase[-1].weight.grad.norm() for level in net.levels])
    decoder = torch.stack([level.calibrate[-1].weight.grad.norm() for level in net.levels])
    if not (tx.sum() > 0 and decoder.sum() > 0):
        raise FloatingPointError('收发端没有收到位移梯度')
    if opt is not None:
        step_and_measure(net, opt, tree, spec.snr, row)
    return dict(**asdict(spec), **row, kind=key, points=len(p.points), loss=loss.item(),
                grad_norm=norm.item(), tx_grad=tx.tolist(), rx_grad=decoder.tolist(),
                estimated_snr=-10*math.log10(rx.power))


@torch.no_grad()
def windows(model, attr, scenes, config, capture=False):
    """留出空间窗口在整个预训练中固定。原第三轮和新第三轮配对复用噪声。"""
    rows = []
    tail = model.relative_tail
    try:
        for i, scene in enumerate(scenes):
            for j, key in enumerate(LAYOUTS):
                for db in DB:
                    spec = visit(scene, 'codec', 0, config, (i*16+4*j, db))
                    part, q = sample(scene, spec, key)
                    p, _ = allocated_packet(part, attr, q, 3, db, spec.draw, config.attribute_batch)
                    expected = AllocationUses(part, q, 3).fields
                    entry = dict(scene=scene.name, start=spec.start, snr=db, draw=spec.draw,
                                 layout=key, tier_sha256=tier_hash(q), uses=sum(expected.values()))
                    for name in (('base', 'new') if capture else ('new',)):
                        model.relative_tail = None if name == 'base' else tail
                        rx, tree = link(model, part, p, spec)
                        ledger(p, rx, expected)
                        entry[name] = offset_loss(tree, scene.geom.span.to(rx.unit))[1]
                    rows.append(entry)
    finally:
        model.relative_tail = tail
    return rows


def report_window(out, model, attr, scenes, config, done):
    path = out/'windows'/f'{done:06d}.json'
    if path.exists():
        return
    rows = windows(model, attr, scenes, config, capture=done == 0)
    baseline = read(path.parent/'000000.json')['rows'] if done else rows
    if len(rows) != len(baseline):
        raise ValueError('验证窗口不全')
    for row, old in zip(rows, baseline):
        if any(row[k] != old[k] for k in ('scene', 'start', 'snr', 'draw', 'tier_sha256', 'uses')):
            raise ValueError('验证窗口、布局、噪声或账本改变')
        row['base'] = old['base']
    ratio = {str(db): mean(row['new']['high_rmse']/row['base']['high_rmse']
                           for row in rows if row['snr'] == db) for db in DB}
    write(path, dict(step=done, rows=rows, high_rmse_ratio=ratio))
    print('windows', done, 'high RMSE new/base', {k: round(v, 4) for k, v in ratio.items()}, flush=True)


def checkpoint(out, plan, tail, opt, step, archive):
    state = dict(plan=plan, step=step, state=tail.state_dict(), optimizer=opt.state_dict(),
                 offset=(out/'training.jsonl').stat().st_size)
    tmp = out/'checkpoint.tmp'
    torch.save(state, tmp)
    tmp.replace(out/'latest.pt')
    if archive:
        torch.save(state, tmp)
        tmp.replace(out/f'step_{step:06d}.pt')


def restore(out, plan, tail, opt):
    path = out/'latest.pt'
    if not path.exists():
        if (out/'training.jsonl').exists() and (out/'training.jsonl').stat().st_size:
            raise ValueError('缺少续训检查点')
        return 0
    state = load(path)
    if state['plan'] != plan or (out/'training.jsonl').stat().st_size < state['offset']:
        raise ValueError('检查点与日志或训练计划不匹配')
    tail.load_state_dict(state['state'])
    opt.load_state_dict(state['optimizer'])
    with (out/'training.jsonl').open('r+b') as f:
        f.truncate(state['offset'])
    return state['step']


@torch.no_grad()
def render_pair(model, attr, scene, spec, q, batch, expected, measure, reference=None):
    p, _ = allocated_packet(scene, attr, q, 3, spec.snr, spec.draw, batch)
    tag = tier_hash(q)
    scores = {}
    tail = model.relative_tail
    try:
        for arm in ('base', 'new'):
            if arm == 'base' and reference:
                if (reference['fields'] != expected or reference['tier_sha256'] != tag
                        or reference['snr_db'] != spec.snr or reference['draw'] != spec.draw):
                    raise ValueError('冻结的中心基线与本轮不同')
                scores[arm] = reference['scores'].get('learned6', reference['scores'].get('received'))
                continue
            model.relative_tail = None if arm == 'base' else tail
            rx = model(p.points, p.counts, scene.geom, p.gains, spec.snr, spec.draw,
                       gain_counts=p.gain_counts())
            report = ledger(p, rx, expected)
            scores[arm] = measure(decoded_scene(attr, p, rx, batch))
            del rx
    finally:
        model.relative_tail = tail
    if any([v['name'] for v in s['views']] != list(spec.views) for s in scores.values()):
        raise ValueError('配对相机顺序不一致')
    delta = {k: scores['new'][k]-scores['base'][k] for k in ('source_psnr', 'photo_psnr')}
    return dict(**report, **asdict(spec), tier_sha256=tag, scores=scores, delta=delta)


def image_check(model, attr, scene, specs, key, q, fields, batch, measure, out, archive=None):
    folder = out/scene.name/key
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, spec in enumerate(specs):
        path = folder/f'{i}.json'
        if not path.is_file():
            ref = read(archive/path.name) if archive else None
            write(path, render_pair(model, attr, scene, spec, q, batch, fields, measure, ref))
        row = read(path)
        if (row['tier_sha256'] != tier_hash(q) or row['fields'] != fields or row['draw'] != spec.draw
                or row['snr'] != spec.snr or row['views'] != list(spec.views)):
            raise ValueError('续跑时验证记录不符')
        rows.append(row)
    result = dict(uses=sum(fields.values()), trials=len(rows), snr=specs[0].snr,
                  delta={k: mean(x['delta'][k] for x in rows) for k in ('source_psnr', 'photo_psnr')})
    print(out.name, scene.name, key, result, flush=True)
    return result


def validate_render(args, model, attr, scenes, config, step, final):
    out = args.out/f'validation_{step:06d}'
    if (out/'complete.json').exists():
        return
    summary = {}
    for scene in scenes:
        specs = specs_for(scene, 'validation', config, args.trials)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, only_spec=True)
        result = summary[scene.name] = {}
        for key in ('q3', 'b80'):
            path = args.curve/scene.name/key/'tiers.npy'
            q = checked_tiers(np.load(path, allow_pickle=False), len(scene.raw), 3)
            fields = AllocationUses(scene, q, 3).fields
            for db in ((10., 5., 7.25, 15.) if final else (10.,)):
                paired = [replace(s, snr=db) for s in specs]
                ref = args.impact/scene.name/key if db == 10. else None
                name = f'{key}_{db:g}'
                result[name] = image_check(model, attr, scene, paired, name, q, fields,
                                           config.attribute_batch, measure, out, ref)
        del measure
    write(out/'complete.json', summary)


def test_locked(args, model, attr, records, config):
    out = args.out/'test'
    result = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        specs = specs_for(scene, 'test', config, args.trials)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, only_spec=True)
        result[scene.name] = {}
        for key, q, fields, _ in layouts(scene, args.reference, specs):
            ref = args.center_test/scene.name/key
            result[scene.name][key] = image_check(model, attr, scene, specs, key, q, fields,
                                                  config.attribute_batch, measure, out, ref)
        del measure
    write(out/'complete.json', result)
    return result


def experiment_plan(args, config, plan):
    before = read(args.impact/'plan.json')
    test = read(args.center_test/'plan.json')
    for parent in (before, test):
        compare(plan, parent, calibrated=True)
        if plan['center_sha256'] != parent['center_sha256'] or parent['trials'] != args.trials:
            raise ValueError('基线中心或噪声试次不一致')
    if (before['version'] != 'relative_impact_v1' or before['split'] != 'validation'
            or before['reference_plan'] != digest(args.curve/'plan.json')
            or test['version'] != 'context_center_transfer_v1' or test['split'] != 'test'
            or test['ply_sha256'] != plan['ply_sha256']
            or any(digest(args.reference/k/'plan.json') != h for k, h in test['reference_plans'].items())):
        raise ValueError('需要对应的验证集与独立测试基线')
    plan.update(version='relative_joint_v1', impact_sha256=digest(args.impact/'complete.json'),
                test_sha256=digest(args.center_test/'complete.json'), steps=args.steps,
                render_steps=args.render_steps, train=list(SCENES[:2]), heldout=SCENES[2],
                snr_training=[config.snr_min, config.snr_max], validation_snr=list(DB),
                training_layouts=list(LAYOUTS), batch_blocks=config.blocks, seed=config.seed,
                views_per_step=config.views_per_step, attribute_condition_db=10.,
                tail_weight=TAIL_WEIGHT, xyz_weight=config.xyz_weight, lr=args.lr, render_lr=args.render_lr,
                tail='levels 4..8 round 3, one learned unit-energy complex symbol per signed axis',
                estimate='shared range likelihood and normalized prefix candidates',
                range_bins=RANGE_COUNT, candidates=CANDIDATES, validation_every=500,
                selection='final fixed step, test after both phases')
    if args.frequency_lr_scale != 1. or args.grouped_frequency_limits is not None:
        plan.update(frequency_lr_scale=args.frequency_lr_scale,
                    clipping='per_level_component' if args.grouped_frequency_limits else 'global',
                    frequency_limits=args.grouped_frequency_limits, clip_norm=1.)
    return plan


def run(args):
    model, attr, records, config, _, metadata = prepare(args, SCENES)
    plan = experiment_plan(args, config, metadata)
    scenes = list(sources(args.manifest, args.root, {n: records[n] for n in SCENES[:2]}))
    if getattr(args, 'local_interpolation', False):
        count = min(128, args.steps)
        grid = initial_grid(list(model.net)[3:8], grid_windows(scenes, config, args.steps, count))
        plan.update(local_grid=grid, initialization_windows=count, clipping='per_level_component',
                    clip_norm=1., mapping='local_phase_v1')
        print('local grid', grid, flush=True)
    start(args, plan)
    (args.out/'windows').mkdir(exist_ok=True)
    torch.manual_seed(config.seed)
    tail = RelativeChannel(plan.get('local_grid')).to(attr.attr_mean.device)
    if any(p.requires_grad for p in [*model.parameters(), *attr.parameters()]):
        raise ValueError('位移实验的底座必须冻结')
    model.relative_tail = tail
    opt = make_optimizer(tail, args.lr, args.frequency_lr_scale, args.grouped_frequency_limits)
    begin = restore(args.out, plan, tail, opt) if args.resume else 0
    pause = getattr(args, 'pause_at', None)
    total = pause or (args.steps if args.stop_after_codec else args.steps+args.render_steps)
    if begin > total:
        raise ValueError('存档进度已超过指定停止位置')
    if begin == 0 and not (args.out/'render_check.json').exists():
        # 预先检查全场景反传与显存峰值，跳过参数更新。正式训练按固定种子重现。
        scene = scenes[0]
        spec = visit(scene, 'render', 50000+args.steps+4, config)
        torch.cuda.reset_peak_memory_stats()
        check = train_step(model, attr, config, scene, spec, 'q3', None, scene.views())
        check.update(peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if not check['xyz_image_grad'] > 0:
            raise ValueError('全场景渲染缺少位置梯度')
        write(args.out/'render_check.json', check)
        print('render check', scene.name, 'MiB', round(check['peak_mib']),
              'gradient', check['xyz_image_grad'], flush=True)
    if begin == 0 or begin % 500 == 0:
        report_window(args.out, model, attr, scenes, config, begin)
    if begin == args.steps:
        validate_render(args, model, attr, scenes, config, begin, False)
    views = {}
    for i in range(begin, total):
        done = i+1
        scene, key, spec = schedule(scenes, config, i, args.steps)
        rendering = i >= args.steps
        if rendering:
            set_base_lr(opt, args.render_lr)
            if scene.name not in views:
                views[scene.name] = scene.views()
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        row = train_step(model, attr, config, scene, spec, key, opt, views.get(scene.name))
        row.update(step=done, phase='render' if rendering else 'codec', seconds=time.monotonic()-t0,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
        append(args.out/'training.jsonl', row)
        if i == begin or i == args.steps or done % (10 if rendering else 25) == 0:
            print(row['phase'], done, scene.name, key, 'dB', round(spec.snr, 3),
                  'loss', round(row['loss'], 7), 'grad', round(row['grad_norm'], 5),
                  'sec', round(row['seconds'], 3), 'MiB', round(row['peak_mib']), flush=True)
        archive = done in (args.steps, total) or done % (250 if rendering else 1000) == 0
        if done in (1, args.steps+1) or archive or done % (10 if rendering else 100) == 0:
            checkpoint(args.out, plan, tail, opt, done, archive)
        if done % 500 == 0 or done in (args.steps, total):
            report_window(args.out, model, attr, scenes, config, done)
        if done == args.steps:
            validate_render(args, model, attr, scenes, config, done, False)
    if pause:
        print('paused', total, args.out, flush=True)
        return
    if args.stop_after_codec:
        validation = read(args.out/f'validation_{total:06d}'/'complete.json')
        write(args.out/'codec_complete.json', dict(step=total, validation=validation))
        print('codec complete', total, args.out, flush=True)
        return
    views.clear()
    validate_render(args, model, attr, scenes, config, total, True)
    del scenes
    result = test_locked(args, model, attr, records, config)
    write(args.out/'complete.json', dict(step=total, test=result))
    print('complete', args.out, flush=True)


if __name__ == '__main__':
    parser = arguments()
    for name in ('center-run', 'curve', 'impact', 'center-test', 'reference'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--render-steps', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=.0005)
    parser.add_argument('--render-lr', type=float, default=.00005)
    parser.add_argument('--frequency-lr-scale', type=float, default=1.,
                        help='两个阶段中仅对 basis.weight 生效的学习率倍数')
    parser.add_argument('--grouped-frequency-limits', type=float, nargs=5,
                        help='按第 4～8 层分别给出频率裁剪上限。各层相位和校准网络分别按 1 裁剪')
    parser.add_argument('--local-interpolation', action='store_true',
                        help='用可学习的局部网格和多尺度特征生成第 4～8 层第三轮码字')
    parser.add_argument('--pause-at', type=int,
                        help='在预训练中途完成存档和窗口验证后暂停，去掉该选项并加 --resume 可继续')
    parser.add_argument('--stop-after-codec', action='store_true',
                        help='完成预训练和整场验证后暂停，去掉此选项并加 --resume 可继续渲染微调')
    parsed = parser.parse_args()
    if parsed.pause_at is not None and not 0 < parsed.pause_at < parsed.steps:
        parser.error('暂停步数必须在预训练开始和结束之间')
    if parsed.local_interpolation and (parsed.frequency_lr_scale != 1. or parsed.grouped_frequency_limits):
        parser.error('局部位移网格没有频率参数')
    if (not 1 <= parsed.steps <= 1000000 or not 1 <= parsed.render_steps <= 100000
            or not 0. < parsed.lr < 1. or not 0. < parsed.render_lr < 1.):
        parser.error('训练步数或学习率无效')
    if (not math.isfinite(parsed.frequency_lr_scale) or parsed.frequency_lr_scale <= 0
            or any(not math.isfinite(x) or x <= 0 for x in parsed.grouped_frequency_limits or [])):
        parser.error('频率学习率倍数及梯度上限必须是有限正数')
    run(parsed)
