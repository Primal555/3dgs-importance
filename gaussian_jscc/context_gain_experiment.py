"""先用训练场景的真实增益校准，再固定实际收到的属性和坐标，配对测量增益误差。"""
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, arguments, bundle, make_policy, specs_for, start
from .context_gain import MODES, VERSION, configure, fit
from .displacement_evaluation import real_cost, reference_views
from .online_geometry_scene import BLOCK, decoded_scene, encode_block_batch, sources
from .online_geometry_training import digest, load, read, write
from .progressive_allocation_codec import allocated_packet


@torch.no_grad()
def collect(scene, attr, policy, ref, config, plan, seed):
    """同一原始块在所有布局里属于同一分组。剔除空块和没有发送的层。"""
    device = attr.attr_mean.device
    valid = policy.data.valid
    held = torch.randperm(len(valid), generator=torch.Generator().manual_seed(seed)) % 5 == 0
    attr.set_scene_geometry(scene.geom)
    samples = [[[] for _ in range(3)] for _ in range(2)]
    for tag in plan['layouts']:
        if tag[0] == 'q':
            q = valid.long()*int(tag[1:])
        else:
            q = policy.allocate(plan['gaps'], ref*int(tag[1:])//100)
        for start_at in range(0, len(valid), config.attribute_batch):
            sl = slice(start_at, start_at+config.attribute_batch)
            raw = scene.raw[sl.start*BLOCK:sl.stop*BLOCK]
            local = q[sl]
            if not local.any():
                continue
            _, gains, _, _ = encode_block_batch(scene, attr, raw, local.to(device), start_at)
            for j, col in enumerate(gains.cpu().T):
                occupied = (local > j).any(1)
                for split in (0, 1):
                    samples[split][j].append(col[occupied & (held[sl] == bool(split))])
        print('sampled', scene.name, tag, flush=True)
    return [[torch.cat(v) for v in split] for split in samples]


def calibrate(args):
    if args.gain_checkpoint is not None or args.steps < 1:
        raise ValueError('需要未校准的基座和正数步数')
    model, attr, net, records, config, _, plan = bundle(args, SCENES[:2])
    plan.update(version=VERSION, seed=args.seed, steps=args.steps, scenes=list(SCENES[:2]),
                layouts=['q1', 'q2', 'q3', 'b50', 'b65', 'b85', 'b100', 'b120'],
                validation='one fifth of original blocks, held out across layouts',
                loss='mean log per-level squared log2 error with 0.05 worst 2 percent',
                training_snr_db=[5., 15.], gain_complex_uses=6)
    start(args, plan)
    train, held = [], []
    for index, scene in enumerate(sources(args.manifest, args.root, records)):
        path = args.out/(scene.name+'.pt')
        if not path.is_file():
            policy, ref, _ = make_policy(scene, attr, net, config, plan)
            samples = collect(scene, attr, policy, ref, config, plan, args.seed+index)
            del policy
            torch.save(samples, path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        a, b = load(path)
        train.append(a)
        held.append(b)
        print(scene.name, 'fit', list(map(len,a)), 'held', list(map(len,b)), flush=True)

    def batch(values):
        return [torch.cat(cols).to(attr.attr_mean.device) for cols in zip(*values)]

    checkpoint, report = fit(model, batch(train), batch(held), plan, args.steps, args.seed)
    torch.save(checkpoint, args.out/'selected.tmp')
    (args.out/'selected.tmp').replace(args.out/'selected.pt')
    write(args.out/'complete.json', report)
    print('selected', report['selected'], report['step'], flush=True)


def gain_errors(p, received):
    widths = torch.as_tensor(p.gain_counts(), device=p.gains.device)
    stats = []
    for j in range(p.gains.shape[1]):
        live = widths > j
        log = p.gains[live, j].log2()
        error = received[live, j].log2()-log
        stats.append(dict(n=len(log), log_mean=float(log.mean()), bias=float(error.mean()),
                          mae=float(error.abs().mean()), p99=float(error.abs().quantile(.99))))
    return stats


@torch.no_grad()
def assess(scene, key, args, model, attr, config, objective, plan, checkpoint):
    folder = args.out/scene.name/key
    folder.mkdir(parents=True, exist_ok=True)
    ref = args.curve/scene.name/key
    q = torch.as_tensor(np.load(ref/'tiers.npy', allow_pickle=False)).long()
    specs = specs_for(scene, 'validation', config, args.trials)
    device = attr.attr_mean.device
    measure = reference_views(scene, specs[0], device, objective=objective, only_spec=True)
    expected = AllocationUses(scene, q, 3).fields
    rows = []
    for i, spec in enumerate(specs):
        path = folder/f'{i}.json'
        old = read(ref/f'{i}.json')
        if (old['draw'] != spec.draw or old['tier_sha256'] != tier_hash(q) or old['fields'] != expected
                or old['snr_db'] != spec.snr or [x['name'] for x in old['received']['views']] != list(spec.views)):
            raise ValueError('原始曲线未通过配对检查')
        if path.exists():
            rows.append(read(path))
            continue
        configure(model, checkpoint, 'original', plan)
        p, _ = allocated_packet(scene, attr, q, 3, spec.snr, spec.draw, config.attribute_batch, clean=False)
        widths = p.gain_counts()
        rx = model(p.points, p.counts, scene.geom, p.gains, spec.snr, spec.draw, gain_counts=widths)
        if real_cost(p, rx) != expected:
            raise ValueError('实发账本不一致')
        result = {}
        for arm in (*MODES, 'known_gain', 'known_xyz', 'both_known'):
            trial = rx
            if arm in MODES[1:]:
                configure(model, checkpoint, arm, plan)
                _, gain, power, _, fields = model.common(scene.geom, p.gains, spec.snr, spec.draw, gain_counts=widths)
                # 同样的三份独立噪声，分支间只替换接收增益。完整链路另走曲线评估。
                if fields['gain'] != expected['gain'] or abs(rx.power-power) > 1e-6:
                    raise ValueError('增益开销或噪声样本不一致')
                trial = replace(rx, gains=gain)
            if arm in ('known_xyz', 'both_known'):
                frame = torch.cat((scene.geom.lower, scene.geom.span)).to(device)
                trial = replace(trial, unit=rx.unit.new_tensor(p.points), frame=frame)
            if arm in ('known_gain', 'both_known'):
                trial = replace(trial, gains=p.gains)
            full = measure(decoded_scene(attr, p, trial, config.attribute_batch))
            if arm == 'original' and any(abs(full[k]-old['received'][k]) > .002
                                         for k in ('source_psnr', 'photo_psnr')):
                raise ValueError('未复现归档的原始 PSNR')
            score = objective.with_clean(full['source_mse'], full['structure_error'], old['clean']['photo_mse'])
            result[arm] = dict(**full, **score, gains=gain_errors(p, trial.gains))
            print('paired', scene.name, key, i, arm, round(full['source_psnr'], 5),
                  round(full['photo_psnr'], 5), flush=True)
        row = dict(draw=spec.draw, tier_sha256=tier_hash(q), fields=expected,
                   measured_uses=sum(expected.values()), results=result)
        write(path, row)
        rows.append(row)
    return {k: {m: sum(x['results'][k][m] for x in rows)/len(rows)
                for m in ('source_psnr', 'photo_psnr', 'structure_error', 'allocation_distortion')}
            for k in rows[0]['results']}


def evaluate(args):
    if args.curve is None or args.gain_checkpoint is None:
        raise ValueError('配对需要冻结曲线和增益检查点')
    checkpoint = load(args.gain_checkpoint)
    model, attr, _, records, config, objective, plan = bundle(args, SCENES[:2])
    prior = read(args.curve/'plan.json')
    if (prior['version'] != 'context_curve_v1' or prior['split'] != 'validation'
            or any(v != prior[k] for k, v in plan.items() if k not in ('gain_sha256', 'gain_mode'))):
        raise ValueError('配对所用权重、场景或协议改变')
    plan.update(version='context_gain_pair_v1', reference_plan=digest(args.curve/'plan.json'),
                diagnostics_only=['known_gain', 'known_xyz', 'both_known'],
                fixed='received geometry, AWGN attribute symbols and SNR estimate')
    start(args, plan)
    begin = time.monotonic()
    results = {}
    for scene in sources(args.manifest, args.root, records):
        results[scene.name] = {}
        for key in ('q2', 'b80', 'q3', 'q1'):
            results[scene.name][key] = assess(scene, key, args, model, attr, config, objective, plan, checkpoint)
            write(args.out/'progress.json', results)
    write(args.out/'complete.json', dict(results=results, seconds=time.monotonic()-begin))


def main():
    parser = arguments()
    parser.add_argument('phase', choices=['fit', 'evaluate'])
    parser.add_argument('--curve', type=Path)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=6143)
    args = parser.parse_args()
    (calibrate if args.phase == 'fit' else evaluate)(args)


if __name__ == '__main__':
    main()
