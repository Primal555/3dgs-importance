"""从已验证的 q0/q1 网络出发，固定块内四档点数学习升级和重入。"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .context_allocation import assess_layout, stress_layout, summarize
from .context_allocation_cost import AllocationUses
from .context_joint import (Reentry, Upgrade, assign, candidate_features, candidates, counts,
                            fit_reentry, predict, upgrade_loss)
from .context_keep import ContextKeep, blocks, original_order, partition, prepare
from .context_keep_experiment import choose, local_deltas
from .displacement_evaluation import presentation, real_cost, reference_views, snapshot
from .displacement_experiment import base_args, frozen_base, install
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import digest, visit, write
from .progressive_allocation_codec import allocated_packet, allocation_endpoint
from .progressive_allocation_objective import CleanPhotoDistortion
from .rendering import render


@torch.no_grad()
def deliver(model, attr, scene, layout, draw, batch, *, clean, decode_batch=None, encode_batch=None):
    # 纯档的包内行序等于保留点的 Morton 顺序。混档只按原块切片，块内允许重排。
    q = original_order(scene, layout)
    p, direct = allocated_packet(scene, attr, q, 3, 10., draw, batch, clean=clean,
                                 encode_batch=encode_batch)
    expected = (layout > 0).sum(1).numpy()
    if not np.array_equal(p.counts, expected[expected > 0]):
        raise ValueError('发送与接收的原块保留数不匹配')
    rx = model(p.points, p.counts, scene.geom, p.gains, 10., draw, gain_counts=p.gain_counts())
    if real_cost(p, rx) != AllocationUses(scene, q, 3).fields:
        raise ValueError('实发复信道使用次数不匹配')
    return decoded_scene(attr, p, rx, decode_batch or batch), direct


def marginal_gain(raws, valid, cameras, reference, objective, rng):
    """同一背景下比较三种恢复的可见性梯度。固定保留集时照片旁路抵消。"""
    device = raws[0].device
    n = int(valid.sum())
    if any(len(raw) != n for raw in raws) or len(raws) != 3:
        raise ValueError('需要三个全场景、同点序的重建结果')
    folds = partition(valid, 6, rng)[valid]
    roles = torch.randint(3, (n,), generator=rng).to(device)
    canvas = raws[0].clone()
    for k in (1, 2):
        canvas[roles == k] = raws[k][roles == k]
    gain = canvas.new_zeros(n, 2)
    for fold in range(6):
        missing = (folds == fold).to(device)
        m = int(missing.sum())
        if m == 0:
            continue
        # 每次关闭同一组点，将其 q1、q2、q3 重建都置于零掩码，使用同一图像残差。
        cloud = torch.cat([canvas[~missing]]+[x[missing] for x in raws])
        gate = canvas.new_zeros(len(cloud))
        gate[:n-m] = 1
        gate.requires_grad_(True)
        total = canvas.new_zeros(m, 2)
        for camera in cameras:
            image = render(cloud, camera, reference.degree, reference.white_background, existence=gate)
            loss = objective.combine(objective.components(image, reference.get(camera, device)))
            grad, = torch.autograd.grad(loss, gate)
            g = grad[n-m:].reshape(3, m)
            total += (g[:1]-g[1:]).T
        gain[missing] = total/len(cameras)
        print('upgrade survey', fold+1, m, int(total.count_nonzero()), flush=True)
    if not torch.isfinite(gain).all() or not gain.any():
        raise FloatingPointError('未测到有效的正档升级反馈')
    result = torch.zeros(*valid.shape, 2)
    result[valid] = gain.cpu()
    return result


def train_upgrade(net, data, score, keep, gain, rng, args):
    device = next(net.parameters()).device
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    for epoch in range(args.epochs):
        losses = []
        for rows in torch.randperm(len(keep), generator=rng).split(args.batch):
            sample = data.batch(rows, device)
            pred = net(sample, score[rows].to(device), keep[rows].to(device))
            loss = upgrade_loss(pred, gain[rows].to(device), sample.valid)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        print('upgrade epoch', epoch+1, 'rank loss', sum(losses)/len(losses), flush=True)


def value_reentry(model, attr, scene, data, fixed, probes, draws, cameras, reference, objective, config, out):
    labels = []
    budget = counts(fixed, data.valid)
    for i, draw in enumerate(draws):
        print('local calibration', i+1, 'base', draw, flush=True)
        base = deliver(model, attr, scene, fixed, draw, config.attribute_batch, clean=True)
        deltas = []
        for k in (1, 2, 3):
            layout = probes.apply(fixed, torch.full_like(probes.rows, k))
            if not torch.equal(counts(layout, data.valid), budget):
                raise ValueError('重入改变了块内预算')
            other = deliver(model, attr, scene, layout, draw, config.attribute_batch, clean=True)
            print('candidate', k, 'draw', draw, flush=True)
            delta = local_deltas(base, other, data.quota, probes.rows, cameras, reference, objective)
            del other
            deltas.append(delta)
            write(out/f'local_{i}_q{k}.json', dict(draw=draw, candidate=k, deltas=delta.tolist()))
        del base
        labels.append(torch.stack(deltas, 1))
    return torch.stack(labels)


def decide(fixed, valid, pairs, actions):
    matched = pairs.apply(fixed, actions.clamp_max(1))
    joint = pairs.apply(fixed, actions)
    if not torch.equal(joint > 0, matched > 0):
        raise ValueError('重入配对的保留名单不相同')
    if any(not torch.equal(counts(q, valid), counts(fixed, valid)) for q in (joint, matched)):
        raise ValueError('重入配对开销不一致')
    return matched, joint


def validate(model, attr, scene, index, choices, config, objective, args):
    out = args.out/scene.name
    out.mkdir()
    specs = [presentation(scene, index, config, i, 10.) for i in range(args.trials)]
    measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective)
    results, fields, clean = [], None, {}
    for i, spec in enumerate(specs):
        trial = {}
        for key, layout in choices.items():
            q = original_order(scene, layout)
            if i == 0:
                np.save(out/f'{key}.npy', q.numpy().astype(np.uint8))
            # 四组都独立重编码，首轮分别重建纯语义图，检查两对保留集合。
            row = assess_layout(model, attr, scene, q, 3, spec, config.attribute_batch, measure,
                                objective, clean.get(key))
            if fields is None:
                fields = row['fields']
            if row['fields'] != fields:
                raise ValueError('各项实发开销存在差异')
            clean[key] = row['clean']
            trial[key] = row
            write(out/f'{key}_{i}.json', row)
            rx = row['received']
            print(scene.name, i, key, row['measured_uses'], 'source', round(rx['source_psnr'], 5),
                  'photo', round(rx['photo_psnr'], 5), 'clean', round(clean[key]['photo_psnr'], 5),
                  flush=True)
        results.append(trial)
    summary = summarize(results)
    for a, b in [('priority', 'fixed'), ('fixed', 'matched'), ('matched', 'joint'), ('fixed', 'joint')]:
        left, right = (summary['layouts'][key] for key in (a, b))
        summary['deltas'][b+'_minus_'+a] = {k: right[k]-v for k, v in left.items()}
    write(out/'complete.json', summary)
    return summary


def load_survey(path, info, source_hash, vector_hash, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    plan = json.loads((path.parent/'plan.json').read_text(encoding='utf8'))
    if (path.name != 'survey.pt' or ck['version'] != 'context_keep_q1_v1' or
            ck['endpoint'] != info or info['through'] != 3 or plan['coordinate_sha256'] != source_hash or
            ck['snapshot_sha256'] != vector_hash or plan['training_scene'] != 'truck'):
        raise ValueError('需要同一组三档和坐标权重上训练的 Truck 初选网络')
    net = ContextKeep()
    net.load_state_dict(ck['policy'])
    return net.to(device).eval().requires_grad_(False)


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.2)
    device = torch.device(args.device)
    start = time.monotonic()
    model, _, records, config, _ = frozen_base(args, device)
    names = ('truck', 'playroom')
    indices = [list(records).index(name) for name in names]
    records = {k: records[k] for k in names}
    attr, info = allocation_endpoint(args.attribute, records, device)
    model.fine.dense_grid = True
    source_hash, vector_hash = digest(args.source), digest(args.snapshot)
    step, arms = snapshot(args.snapshot, source_hash, device, model)
    install(model, arms['vector'])
    frozen = load_survey(args.survey, info, source_hash, vector_hash, device)
    objective = CleanPhotoDistortion('mse_ssim', info['ssim_weight'], 1.)
    rng = torch.Generator().manual_seed(args.seed)
    views = random.Random(args.seed).sample(records['truck']['train_view_names'], args.views+args.pair_views)
    upgrade = Upgrade().to(device)
    gate = Reentry()
    plan = dict(version='context_joint_q0_v1', seed=args.seed, endpoint=info, survey_sha256=digest(args.survey),
                coordinate_sha256=source_hash, snapshot_sha256=vector_hash, snapshot_step=step,
                training_scene=names[0], transfer_scene=names[1], snr_db=10., trials=args.trials,
                upgrade_views=views[:args.views], reentry_views=views[args.views:],
                ply_sha256={k: records[k]['ply_sha256'] for k in names},
                epochs=args.epochs, batch=args.batch, probes=args.probes, noise_draws=args.draws,
                objective=objective.identity(), quotas='q0..q3 counts of the stress layout in each Morton block',
                cost='measured JSCC complex channel uses, public tier sequence and block lengths',
                upgrade='same-background closed-mask gradient of three full-tier reconstructions',
                reentry='paired packet, local substitution of one reconstructed block, q0 as reference',
                validation='whole re-encoded scene, original attribute noise slots and geometry stream slots')
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/'plan.json', plan)
    print('start frozen', info['step'], 'vector', step, 'survey', plan['survey_sha256'], flush=True)
    result = {}
    for index, scene in zip(indices, sources(args.manifest, args.root, records)):
        stress = blocks(stress_layout(scene, 3, info['seed'])[scene.order])
        data = prepare(scene, attr, (stress > 0).sum(1), config.attribute_batch)
        score, keep = choose(frozen, data, args.batch)
        old = np.load(args.survey.parent/scene.name/'survey.npy', allow_pickle=False)
        if not np.array_equal(original_order(scene, keep).numpy(), old):
            raise ValueError('初选网络未能复现同一批保留点')
        budget = counts(stress, data.valid)
        priority = assign(keep, budget, torch.stack((score, score), -1))
        train = scene.name == names[0]
        if train:
            lookup, reference = scene.views()
            draws = [visit(scene, 'render', args.seed+i, config).draw for i in range(1+args.draws)]
            write(args.out/'draws.json', dict(upgrade=draws[0], reentry=draws[1:]))
            raws = []
            for k in (1, 2, 3):
                print('upgrade q', k, draws[0], flush=True)
                raw, _ = deliver(model, attr, scene, data.valid.long()*k, draws[0],
                                 config.attribute_batch, clean=False)
                raws.append(raw)
            del raw
            target = marginal_gain(raws, data.valid, [lookup[n] for n in plan['upgrade_views']],
                                   reference, objective, rng)
            del raws
            train_upgrade(upgrade, data, score, keep, target, rng, args)
            del target
            torch.save(dict(plan=plan, upgrade=upgrade.state_dict()), args.out/'upgrade.pt')
            upgrade.eval().requires_grad_(False)
        gains = predict(upgrade, data, score, keep, args.batch)
        fixed = assign(keep, budget, gains)
        pairs = candidates(fixed, data.valid, score, gains)
        features = candidate_features(data, score, gains, fixed, pairs, frozen, args.batch)
        if train:
            if args.probes > len(pairs.rows):
                raise ValueError('可四档配对的块数小于抽查数量')
            sample = torch.randperm(len(pairs.rows), generator=rng)[:args.probes]
            probes = pairs.subset(sample)
            write(args.out/'probes.json', dict(rows=probes.rows.tolist(), slots=probes.slots.tolist()))
            delta = value_reentry(model, attr, scene, data, fixed, probes, draws[1:],
                                  [lookup[n] for n in plan['reentry_views']], reference, objective, config, args.out)
            used = fit_reentry(gate, features[sample], delta, rng)
            print('calibration', used, 'visible of', len(sample), flush=True)
            gate.eval().requires_grad_(False)
            torch.save(dict(plan=plan, upgrade=upgrade.state_dict(), gate=gate.state_dict()),
                       args.out/'joint.pt')
            del lookup, reference
        actions = gate.decide(features)
        matched, joint = decide(fixed, data.valid, pairs, actions)
        choices = dict(priority=priority, fixed=fixed, matched=matched, joint=joint)
        if any(not torch.equal(counts(q, data.valid), budget) for q in choices.values()):
            raise ValueError('块内四档点数不一致')
        audit = dict(eligible=len(actions), actions=actions.bincount(minlength=4).tolist(),
                     tiers=budget.sum(0).tolist(), positive_changes=int((priority != fixed).sum()))
        write(args.out/(scene.name+'_actions.json'), dict(**audit, rows=pairs.rows.tolist(),
                                                       slots=pairs.slots.tolist(), decision=actions.tolist()))
        print(scene.name, audit, flush=True)
        del data, features
        result[scene.name] = validate(model, attr, scene, index, choices, config, objective, args)
    write(args.out/'complete.json', dict(results=result, seconds=time.monotonic()-start,
                                        peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('complete', args.out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    parser.add_argument('--attribute', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2538)
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--views', type=int, default=12)
    parser.add_argument('--probes', type=int, default=768)
    parser.add_argument('--pair-views', type=int, default=4)
    parser.add_argument('--draws', type=int, default=2)
    parser.add_argument('--trials', type=int, default=3)
    args = parser.parse_args()
    if args.device != 'cuda' or min(args.batch, args.epochs, args.views, args.probes,
                                    args.pair_views, args.draws, args.trials) < 1:
        parser.error('需使用 CUDA，训练及验证计数须为正')
    run(args)


if __name__ == '__main__':
    main()
