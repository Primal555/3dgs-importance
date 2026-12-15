"""固定 10 dB 和每块 q1 点数，单场景训练可迁移的 q0 选择网络。"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .context_allocation import assess_layout, stress_layout, summarize
from .context_allocation_cost import AllocationUses
from .context_keep import (ContextKeep, blocks, challenge, original_order, partition, prepare,
                           rank_loss, scores, select, survey_loss)
from .displacement_evaluation import presentation, real_cost, reference_views, snapshot
from .displacement_experiment import base_args, frozen_base, install
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import append, digest, visit, write
from .progressive_allocation_codec import allocated_packet, allocation_endpoint
from .progressive_allocation_objective import CleanPhotoDistortion
from .rendering import render


@torch.no_grad()
def deliver(model, attr, scene, mask, spec, batch):
    """q1 只有一种正档，包内按保留点在 Morton 块中的原始次序排列。"""
    q = original_order(scene, mask)
    packet, direct = allocated_packet(scene, attr, q, 1, 10., spec.draw, batch, clean=True)
    counts = mask.sum(1).numpy()
    if not np.array_equal(packet.counts, counts[counts > 0]) or not (packet.tiers == 1).all():
        raise ValueError('保留点与实收布局不一致')
    rx = model(packet.points, packet.counts, scene.geom, packet.gains, 10., spec.draw,
               gain_counts=packet.gain_counts())
    if real_cost(packet, rx) != AllocationUses(scene, q, 1).fields:
        raise ValueError('训练布局的复信道使用次数不符')
    return decoded_scene(attr, packet, rx, batch), direct


def photo(camera, device):
    with Image.open(camera.photo_path) as img:
        pic = img.convert('RGB').resize((camera.image_width, camera.image_height))
        return torch.as_tensor(np.asarray(pic, dtype=np.float32)/255., device=device).permute(2, 0, 1)


def survey(recon, valid, cameras, reference, objective, rng, out):
    """固定全 q1 解码结果，估计暂时关闭的点重新出现时对两路损失的影响。"""
    device, folds = recon[0].device, 6
    groups = partition(valid, folds, rng)[valid].to(device)
    benefit = torch.zeros_like(groups, dtype=torch.float32)
    for camera in cameras:
        source = reference.get(camera, device)
        target = photo(camera, device)
        for fold in range(folds):
            missing = groups == fold
            gate = (~missing).float().requires_grad_(True)
            for branch, raw in enumerate(recon):
                image = render(raw, camera, reference.degree, reference.white_background, existence=gate)
                if branch == 0:
                    loss = objective.combine(objective.components(image, source))
                else:
                    loss = objective.clean_weight*(image.double()-target.double()).square().mean()
                grad, = torch.autograd.grad(loss, gate)
                benefit -= grad.masked_fill(~missing, 0) / len(cameras)
        print('survey', Path(camera.photo_path).stem, 'nonzero', int(benefit.count_nonzero()), flush=True)
    if not torch.isfinite(benefit).all() or not benefit.any():
        raise FloatingPointError('暂时关闭的点未获得有效选点梯度')
    write(out/'survey.json', dict(probed=len(benefit), nonzero=int(benefit.count_nonzero()),
                                  positive=int((benefit > 0).sum()), folds=folds))
    return blocks(benefit.cpu())


@torch.no_grad()
def local_deltas(base, other, quota, rows, cameras, reference, objective):
    """每次仅替换一个块的两路重建，固定其余块。共享上层坐标树的跨块影响留给整包验证。"""
    edges = [0, *quota.cumsum(0).tolist()]
    device = base[0].device
    deltas = torch.zeros(len(rows), dtype=torch.float64, device=device)
    for camera in cameras:
        source = reference.get(camera, device)
        target = photo(camera, device)
        def draw(raw):
            return render(raw, camera, reference.degree, reference.white_background)
        image, clean = map(draw, base)
        stats = objective.prepare(image, source)
        work = [raw.clone() for raw in base]
        for i, block in enumerate(rows.tolist()):
            sl = slice(edges[block], edges[block+1])
            for x, y in zip(work, other):
                x[sl] = y[sl]
            change = objective.delta(draw(work[0]), image, source, stats)
            error = draw(work[1]).double()-clean.double()
            photo_delta = ((2*(clean.double()-target.double())+error)*error).mean()
            deltas[i] += objective.combine(change) + objective.clean_weight*photo_delta
            for x, y in zip(work, base):
                x[sl] = y[sl]
        print('exchange', Path(camera.photo_path).stem, 'nonzero', int(deltas.count_nonzero()), flush=True)
    if not torch.isfinite(deltas).all():
        raise FloatingPointError('换点损失异常')
    # 替换后损失上升，优先保留旧点。下降则让 q0 有机会重回布局。
    return (deltas / len(cameras)).float().cpu()


def optimize(net, data, utility, epochs, batch, lr, rng, device, pairs=None):
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    eligible = torch.arange(len(data.valid)) if pairs is None else pairs[0]
    stats = []
    for _ in range(epochs):
        for idx in torch.randperm(len(eligible), generator=rng).split(batch):
            rows = eligible[idx]
            sample = data.batch(rows, device)
            outputs = net(sample)
            loss = survey_loss(outputs, utility[rows].to(device), sample.valid)
            if pairs is not None:
                _, left, right, advantage = pairs
                score = outputs[1]
                i = torch.arange(len(idx), device=device)
                diff = score[i, left[idx].to(device)] - score[i, right[idx].to(device)]
                loss = .5*loss + rank_loss(diff, advantage[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            stats.append(float(loss.detach()))
    return dict(updates=len(stats), mean_loss=sum(stats)/len(stats))


def choose(net, data, batch):
    values = scores(net, data, batch)
    return values, select(values, data.valid, data.quota)


def save_policy(out, name, net, plan):
    torch.save(dict(version=plan['version'], policy=net.state_dict(), endpoint=plan['endpoint'],
                    snapshot_sha256=plan['snapshot_sha256']), out/(name+'.pt'))


def train(net, model, attr, scene, data, plan, objective, config, args, rng):
    lookup, ref = scene.views()
    device = attr.attr_mean.device
    specs = [visit(scene, 'render', args.seed + i, config) for i in range(1+args.rounds)]
    planned = plan['training_views']
    cameras = [[lookup[name] for name in names] for names in planned]
    print('full q1 training draw', specs[0].draw, flush=True)
    full = deliver(model, attr, scene, data.valid, specs[0], config.attribute_batch)
    utility = survey(full, data.valid, cameras[0], ref, objective, rng, args.out)
    del full
    stats = optimize(net, data, utility, args.epochs, args.batch, .002, rng, device)
    save_policy(args.out, 'survey', net, plan)
    values, active = choose(net, data, args.batch)
    initial = active.clone()
    print('survey trained', stats, flush=True)
    append(args.out/'training.jsonl', dict(stage='survey', **stats))
    eligible = torch.where((data.quota > 0) & (data.quota < data.valid.sum(1)))[0]
    if args.pairs*args.rounds > len(eligible):
        raise ValueError('候选块不足以无重复地完成这一轮换点')
    order = eligible[torch.randperm(len(eligible), generator=rng)]
    for i in range(args.rounds):
        rows = order[i*args.pairs:(i+1)*args.pairs]
        alternative, left, right = challenge(values, active, data.valid, rows, rng)
        spec = specs[i+1]
        print('paired packets', i+1, spec.draw, len(rows), flush=True)
        base = deliver(model, attr, scene, active, spec, config.attribute_batch)
        other = deliver(model, attr, scene, alternative, spec, config.attribute_batch)
        delta = local_deltas(base, other, data.quota, rows, cameras[i+1], ref, objective)
        del base, other
        if not delta.any():
            raise ValueError('换点没有测到损失变化')
        pairs = (rows, left, right, delta)
        stats = optimize(net, data, utility, 3, min(32, args.batch), .00015, rng, device, pairs)
        values, new = choose(net, data, args.batch)
        audit = dict(stage='exchange', round=i+1, draw=spec.draw, pairs=len(rows),
                     measurable=int(delta.count_nonzero()), prefer_q0_reentry=int((delta < 0).sum()),
                     promoted=int((new & ~active).sum()), demoted=int((active & ~new).sum()),
                     **stats)
        write(args.out/f'exchanges_{i+1}.json', dict(**audit, blocks=rows.tolist(), left=left.tolist(),
                                                   right=right.tolist(), loss_change=delta.tolist()))
        append(args.out/'training.jsonl', audit)
        print(audit, flush=True)
        active = new
    save_policy(args.out, 'exchange', net, plan)
    return initial, active


@torch.no_grad()
def validate(model, attr, scene, index, choices, config, objective, args):
    out = args.out/scene.name
    out.mkdir()
    specs = [presentation(scene, index, config, trial, 10.) for trial in range(args.trials)]
    measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective)
    results, clean, fields = [], {}, None
    for i, spec in enumerate(specs):
        trial = {}
        for name, mask in choices.items():
            q = original_order(scene, mask)
            if not i:
                np.save(out/f'{name}.npy', q.numpy().astype(np.uint8))
            row = assess_layout(model, attr, scene, q, 1, spec, config.attribute_batch, measure,
                                objective, clean.get(name))
            if fields is None:
                fields = row['fields']
            if row['fields'] != fields:
                raise ValueError('对照各路实发开销不匹配')
            clean[name] = row['clean']
            trial[name] = row
            write(out/f'{name}_{i}.json', row)
            rx = row['received']
            print(scene.name, i, name, row['measured_uses'], 'source', round(rx['source_psnr'], 4),
                  'photo', round(rx['photo_psnr'], 4), 'clean', round(clean[name]['photo_psnr'], 4),
                  flush=True)
        results.append(trial)
    comparison = summarize(results)
    for left, right in [('uniform', 'survey'), ('uniform', 'exchange'), ('survey', 'exchange'),
                        ('stress_keep_q1', 'exchange')]:
        a, b = (comparison['layouts'][key] for key in (left, right))
        comparison['deltas'][right+'_minus_'+left] = {k: b[k]-v for k, v in a.items()}
    write(out/'complete.json', comparison)
    return comparison


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.17)
    device = torch.device(args.device)
    start = time.monotonic()
    model, _, records, config, _ = frozen_base(args, device)
    names = ('truck', 'playroom')
    indices = [list(records).index(k) for k in names]
    records = {k: records[k] for k in names}
    attr, info = allocation_endpoint(args.attribute, records, device)
    model.fine.dense_grid = True
    source_hash = digest(args.source)
    step, arms = snapshot(args.snapshot, source_hash, device, model)
    install(model, arms['vector'])
    objective = CleanPhotoDistortion('mse_ssim', info['ssim_weight'], 1.)
    rng = torch.Generator().manual_seed(args.seed)
    pick = random.Random(args.seed)
    views = records[names[0]]['train_view_names']
    net = ContextKeep().to(device)
    plan = dict(version='context_keep_q1_v1', seed=args.seed, endpoint=info,
                coordinate_sha256=source_hash, snapshot_sha256=digest(args.snapshot), snapshot_step=step,
                training_scene=names[0], transfer_scene=names[1], snr_db=10., trials=args.trials,
                training_views=[pick.sample(views, args.views)] +
                               [pick.sample(views, args.pair_views) for _ in range(args.rounds)],
                validation_views={k: records[k]['validation_view_names'] for k in names},
                ply_sha256={k: records[k]['ply_sha256'] for k in names},
                params=sum(p.numel() for p in net.parameters()), batch=args.batch, epochs=args.epochs,
                pairs=args.pairs, rounds=args.rounds, objective=objective.identity(),
                quota='positive counts of the fixed stress layout per Morton block',
                cost='measured JSCC complex channel uses, public tier sequence and block lengths',
                survey='frozen full-q1 render gradient on temporarily closed rows',
                exchange='one pair per sampled block, matched packets, local render substitution',
                validation='full re-encoding, common original attribute slots and geometry stream slots')
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/'plan.json', plan)
    print('start', plan['params'], 'parameters, frozen codec', info['step'], 'vector', step, flush=True)
    result = {}
    for index, scene in zip(indices, sources(args.manifest, args.root, records)):
        stress = stress_layout(scene, info['through'], info['seed'])
        mask = blocks(stress[scene.order] > 0)
        data = prepare(scene, attr, mask.sum(1), config.attribute_batch)
        uniform = select(torch.rand(mask.shape, generator=torch.Generator().manual_seed(args.seed+100+index)),
                         data.valid, data.quota)
        if scene.name == names[0]:
            survey_mask, final = train(net, model, attr, scene, data, plan, objective, config, args, rng)
        else:
            def transfer(name):
                state = torch.load(args.out/(name+'.pt'), map_location='cpu', weights_only=True)
                net.load_state_dict(state['policy'])
                return choose(net, data, args.batch)[1]
            survey_mask, final = transfer('survey'), transfer('exchange')
        del data
        choices = dict(uniform=uniform, survey=survey_mask, exchange=final, stress_keep_q1=mask)
        if any(not torch.equal(q.sum(1), mask.sum(1)) for q in choices.values()):
            raise ValueError('块内保留数发生变化')
        result[scene.name] = validate(model, attr, scene, index, choices, config, objective, args)
    write(args.out/'complete.json', dict(results=result, seconds=time.monotonic()-start,
                                        peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('complete', args.out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    parser.add_argument('--attribute', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1743)
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--views', type=int, default=12)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--pairs', type=int, default=192)
    parser.add_argument('--pair-views', type=int, default=3)
    parser.add_argument('--trials', type=int, default=3)
    args = parser.parse_args()
    if args.device != 'cuda' or min(args.batch, args.epochs, args.views, args.rounds, args.pairs,
                                    args.pair_views, args.trials) < 1:
        parser.error('需使用 CUDA，训练及验证计数须为正')
    run(args)


if __name__ == '__main__':
    main()
