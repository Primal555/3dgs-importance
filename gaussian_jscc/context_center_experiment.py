"""在当前属性与坐标链路上，比较中心精修末三个符号的两种收发网络。"""
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_center import ARMS, CenterTail, estimate, ledger, risk, subset, tables
from .context_curve_experiment import SCENES, arguments, bundle, specs_for, start
from .displacement_evaluation import real_cost, reference_views
from .online_geometry import tree_sizes
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import digest, load, read, write
from .progressive_allocation_codec import allocated_packet

DB = (5., 7.25, 10., 15.)


@torch.no_grad()
def observations(model, scene, p, db, seed):
    frame, _, power, _, _ = model.common(scene.geom, p.gains, db, seed, gain_counts=p.gain_counts())
    x, span, rx, _ = model.coarse_centers(p.points, p.counts, scene.geom, frame, power, db, seed)
    return x, span, rx


def split_pages(n, seed):
    rng = torch.Generator().manual_seed(seed)
    page = torch.arange(n)//4
    held = (torch.randperm(int(page[-1])+1, generator=rng) % 5 == 0)[page]
    if not held.any() or held.all():
        raise ValueError('需要独立的训练页和验证页')
    return torch.where(~held)[0], torch.where(held)[0]


@torch.no_grad()
def prepare(args, model, attr, records, config):
    train, validation = [], []
    for i, scene in enumerate(sources(args.manifest, args.root, records)):
        # 全 q2 与全 q1、全 q3 在本协议中具有相同的原始点序和中心。
        q = torch.full((len(scene.raw),), 2, dtype=torch.long)
        p, _ = allocated_packet(scene, attr, q, 3, 10., 1700000000+i*4096, config.attribute_batch)
        p.received = None
        for j, db in enumerate(DB):
            seed = 1710000000+1000000*i+8192*j
            x, span, rx = observations(model, scene, p, db, seed)
            active, held = split_pages(len(x), args.seed+i)
            ids = held.to(x.device)
            validation.append((x[ids], span, subset(rx, ids), db, seed, scene.name))
        train.append((scene, p, active.to(x.device)))
        print('pages split', scene.name, 'centers', len(active), len(held), flush=True)
    return train, validation


@torch.no_grad()
def validate(fine, lookup, net, validation):
    totals = {}
    for k in (6, 9):
        rows = []
        for x, span, obs, db, seed, name in validation:
            prediction, uses = estimate(fine, lookup, net, x, span, obs, db, seed, k)
            error = ((prediction-x)*65535.).abs()
            rows.append(dict(scene=name, snr=db, uses=uses, loss=float(risk(prediction, x)),
                             mean=float(error.mean()), p99=float(error.quantile(.99))))
        totals[str(k)] = rows
    return totals


def score(report):
    return mean(v['loss'] for rows in report.values() for v in rows)


def train(args, model, attr, records, config, lookup, plan):
    if (args.out/'fit.json').is_file():
        return
    pools, validation = prepare(args, model, attr, records, config)
    device = attr.attr_mean.device
    torch.manual_seed(args.seed)
    net = CenterTail().to(device)
    fine = model.fine
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=0.)
    control = validate(fine, lookup, None, validation)
    write(args.out/'control.json', control)
    print('control', score(control), flush=True)
    best, selected, history = float('inf'), 0, []
    for begin in range(0, args.steps, 16):
        index = (begin//16) % len(pools)
        scene, packet, train_ids = pools[index]
        rng = torch.Generator().manual_seed(args.seed+begin)
        db = float(torch.rand((), generator=rng))*10.+5.
        x, span, rx = observations(model, scene, packet, db, 1720000000+8192*(begin//16))
        for t in range(begin, min(begin+16, args.steps)):
            k = 6 if t % 2 == 0 else 9
            ids = train_ids[torch.randint(len(train_ids), (32,), generator=rng).to(device)]
            seed = 1730000000+64*t
            optimizer.zero_grad(set_to_none=True)
            pred, _ = estimate(fine, lookup, net, x[ids], span, subset(rx, ids), db, seed, k)
            loss = risk(pred, x[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        step = t+1
        if step % 256 and step != args.steps:
            continue
        report = validate(fine, lookup, net, validation)
        value = score(report)
        if value < best:
            selected, best = step, value
            torch.save(dict(plan=plan, step=step, state=net.state_dict()), args.out/'best.tmp')
            (args.out/'best.tmp').replace(args.out/'best.pt')
        history.append(dict(step=step, score=value, metrics=report))
        write(args.out/'history.json', history)
        print('fit', step, 'risk', value, 'chosen', selected, flush=True)
    if not selected:
        raise ValueError('训练没有产生有效中心权重')
    write(args.out/'fit.json', dict(selected=selected, best=best, control=score(control)))


@torch.no_grad()
def compare(scene, q, spec, expected, model, attr, cfg, measure, lookup, net):
    p, _ = allocated_packet(scene, attr, q, 3, spec.snr, spec.draw, cfg.attribute_batch)
    rx = model(p.points, p.counts, scene.geom, p.gains, spec.snr, spec.draw, gain_counts=p.gain_counts())
    fields = real_cost(p, rx)
    if (fields != expected['fields'] or fields != AllocationUses(scene, q, 3).fields
            or expected['draw'] != spec.draw or expected['snr_db'] != spec.snr
            or [v['name'] for v in expected['received']['views']] != list(spec.views)
            or expected['tier_sha256'] != tier_hash(q)):
        raise ValueError('复现参考布局、预算、噪声或相机失败')
    x, span, coarse, _ = model.coarse_centers(p.points, p.counts, scene.geom, rx.frame, rx.power,
                                              spec.snr, spec.draw)
    old, _ = model.upper(p.points, p.counts, scene.geom, rx.frame, rx.power, spec.snr, spec.draw)
    sizes, _ = tree_sizes(p.counts)
    group = torch.as_tensor(np.repeat(np.arange(len(sizes))//32, sizes), device=old.device)
    received = measure(decoded_scene(attr, p, rx, cfg.attribute_batch))
    if any(abs(received[k]-expected['received'][k]) > .002 for k in ('photo_psnr', 'source_psnr')):
        raise ValueError('未复现原始增益校准链路')
    arms = dict(original=dict(scores=received, fields=fields, uses=sum(fields.values())))
    for key, k in ARMS.items():
        tail = net if key.startswith('learned') else None
        center, uses = estimate(model.fine, lookup, tail, x, span, coarse, spec.snr, spec.draw, k)
        # 与重跑整条链路等价，保留同一份接收位移、量程、块增益和属性码字。
        trial = replace(rx, unit=rx.unit+(center-old)[group])
        report = measure(decoded_scene(attr, p, trial, cfg.attribute_batch))
        updated = ledger(fields, len(center), k, uses)
        arms[key] = dict(scores=report, fields=updated, uses=sum(updated.values()),
                         center_error=float(((center-x)*65535.).abs().mean()))
    return dict(draw=spec.draw, tier_sha256=tier_hash(q), arms=arms)


@torch.no_grad()
def evaluate(args, model, attr, records, config, objective, lookup, plan):
    checkpoint = load(args.out/'best.pt')
    if checkpoint['plan'] != plan or checkpoint['step'] != read(args.out/'fit.json')['selected']:
        raise ValueError('未锁定同一训练计划的中心权重')
    net = CenterTail().to(attr.attr_mean.device).eval()
    net.load_state_dict(checkpoint['state'])
    results = {}
    for scene in sources(args.manifest, args.root, records):
        specs = specs_for(scene, 'validation', config, args.trials)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
        results[scene.name] = {}
        for key in plan['layouts']:
            folder = args.out/scene.name/key
            folder.mkdir(exist_ok=True, parents=True)
            baseline = args.curve/scene.name/key
            q = torch.as_tensor(np.load(baseline/'tiers.npy', allow_pickle=False)).long()
            rows = []
            for i, spec in enumerate(specs):
                output = folder/f'{i}.json'
                if not output.exists():
                    result = compare(scene, q, spec, read(baseline/output.name), model, attr, config, measure,
                                     lookup, net)
                    write(output, result)
                row = read(output)
                if row['tier_sha256'] != tier_hash(q) or row['draw'] != spec.draw:
                    raise ValueError('恢复验证时噪声或布局变化')
                rows.append(row['arms'])
                print(scene.name, key, i, {k: round(v['scores']['photo_psnr'], 5)
                                           for k, v in rows[-1].items()}, flush=True)
            results[scene.name][key] = {k: dict(uses=rows[0][k]['uses'],
                **{m: mean(z[k]['scores'][m] for z in rows)
                   for m in ('photo_psnr', 'source_psnr', 'source_mse', 'structure_error')}) for k in rows[0]}
            write(args.out/'progress.json', results)
        del measure
    write(args.out/'complete.json', dict(results=results, step=checkpoint['step']))


def run(args):
    if args.gain_checkpoint is None or not 1 <= args.steps <= 16000:
        raise ValueError('检查增益权重和训练步数')
    model, attr, _, records, config, objective, plan = bundle(args, SCENES[:2])
    old = read(args.curve/'plan.json')
    if old['split'] != 'validation' or old['version'] != 'context_curve_v1' or any(
            old[k] != v for k,v in plan.items()):
        raise ValueError('使用原始校准增益的全场景验证集作对照')
    plan.update(version='context_center_tail_v1', seed=args.seed, steps=args.steps,
                layouts=['q3', 'b80', 'q2', 'q1'], selection='held-out pages, no image evaluation',
                center_snr_db=[5., 15.], training_layout='q2', arm_rates=ARMS,
                reference_plan=digest(args.curve/'plan.json'))
    start(args, plan)
    lookup = tables(model.fine)
    train(args, model, attr, records, config, lookup, plan)
    evaluate(args, model, attr, records, config, objective, lookup, plan)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--curve', required=True, type=Path)
    parser.add_argument('--seed', default=9873, type=int)
    parser.add_argument('--steps', default=2048, type=int)
    run(parser.parse_args())
