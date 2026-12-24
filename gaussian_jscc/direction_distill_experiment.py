"""训练共享发送端，冻结 q1 与坐标收发器。精确逆变换只用于配对诊断。"""
import argparse
import json
import math
import time
from pathlib import Path
from statistics import fmean

import torch

from .direction_distillation import DirectionSender, direction_loss
from .direction_distill_replay import NAMES, evaluate, prepare
from .displacement_experiment import base_args
from .online_geometry_training import digest, load, read, write
from .spatial_protection import SCAN_PERCENT
from .stable_raster import stable_rasterization
from .value_experiment import save


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    base_args(p)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'teacher'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--steps', type=int, default=3600)
    p.add_argument('--validate-every', type=int, default=600)
    p.add_argument('--sample-blocks', type=int, default=128)
    p.add_argument('--forward-blocks', type=int, default=256)
    p.add_argument('--probe-chunk', type=int, default=96)
    p.add_argument('--eval-chunk', type=int, default=192)
    p.add_argument('--memory-fraction', type=float, default=.93)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=3.e-4)
    p.add_argument('--resume', action='store_true')
    return p


def make_plan(args):
    if (args.device != 'cuda' or not 0 < args.memory_fraction <= 1 or not 0 < args.lr < math.inf
            or min(args.steps, args.validate_every, args.sample_blocks, args.forward_blocks,
                   args.eval_chunk, args.probe_chunk) < 1 or args.steps % len(NAMES)
            or args.validate_every % len(NAMES)):
        raise ValueError('需要 CUDA、正数批量和按三个场景完整轮换的训练及验证步数')
    files = ['layer_01.pt'] + [s+'/'+file for s in NAMES for file in ('directions.pt', 'plan.json', 'q1.json')]
    return dict(version='q1_sender_subspace_distill_v1', hashes={k: digest(args.teacher/k) for k in files},
                steps=args.steps, scenes=list(NAMES), seed=args.seed, lr=args.lr, sample_blocks=args.sample_blocks,
                every=args.validate_every, snr_db=10., rank=4, percent=list(SCAN_PERCENT),
                loss='1 - squared Frobenius overlap / 4 on responsive Gaussians',
                arms=dict(A='natural', B='offline per-point teacher', C='shared sender prediction'),
                limits='independent per basis, protected power <= 4x, donor power >= 0.75x',
                cost='complex channel uses, q1 8 per Gaussian plus measured coordinate JSCC and gain streams',
                scope='diagnostic, public layout, receiver given exact basis and two gains at no cost')


def train_step(sender, optimizer, cache, blocks, rng):
    sender.train()
    idx = torch.randperm(len(cache.features), device=cache.features.device, generator=rng)[:blocks]
    optimizer.zero_grad(set_to_none=True)
    pred = sender(*cache.inputs(idx))
    count = cache.visible[idx]
    loss = direction_loss(pred, cache.target[idx], count)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(sender.parameters(), float('inf'), error_if_nonfinite=True)
    values = torch.stack((loss.detach(), norm, count.sum())).tolist()
    if not values[2] or not math.isfinite(values[0]):
        raise ValueError('有效方向标签为空或训练损失异常')
    optimizer.step()
    return dict(loss=values[0], grad_norm=values[1], supervised=int(values[2]))


def validate(args, attr, prepared, sender, step):
    sender.eval()
    rows = {name: evaluate(args, attr, prepared[name], sender=sender, step=step) for name in NAMES}
    fixed = {name: read(args.out/name/'baseline.json') for name in NAMES}
    summary = dict(step=step)
    for key, group in (('B', fixed), ('C', rows)):
        summary[key] = {t: fmean(r[t] for r in group.values())
                        for t in ('validation_coverage', 'pair_overlap', 'teacher_overlap')}
        for pct in SCAN_PERCENT:
            label = f'{key}_{pct}'
            summary[label] = {k+'_delta_db': fmean(r['delta'][label][i] for r in group.values())
                              for i, k in enumerate(('source', 'photo'))}
            summary[label].update({k: fmean(r['audit'][label][k] for r in group.values())
                                   for k in ('actual_percent', 'reference_percent', 'reference_noise_ratio')})
    write(args.out/f'summary_{step:06}.json', summary)
    print('三个场景等权平均', summary, flush=True)


def run(args):
    plan = make_plan(args)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if (out/'plan.json').exists():
        if not args.resume or read(out/'plan.json') != plan:
            raise ValueError('续训需要相同的模型、教师、步数和采样设置')
        if (out/'complete.json').exists():
            return
    else:
        write(out/'plan.json', plan)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    sender = DirectionSender().to(args.device)
    optimizer = torch.optim.AdamW(sender.parameters(), lr=args.lr, weight_decay=1.e-4)
    rng = torch.Generator(device=args.device).manual_seed(args.seed+47)
    latest = out/'latest.pt'
    step = 0
    if latest.exists():
        state = load(latest)
        if state['plan'] != plan:
            raise ValueError('方向预测网络与存档不一致')
        sender.load_state_dict(state['sender'])
        optimizer.load_state_dict(state['optimizer'])
        rng.set_state(state['rng'])
        step = state['step']
    print(f'发送端方向蒸馏，起始步 {step}，每步 {args.sample_blocks} 块', flush=True)
    attr, prepared = prepare(args, plan['hashes'])
    if any(p.requires_grad for p in attr.parameters()) or attr.training:
        raise RuntimeError('q1 必须完全冻结')
    for name in NAMES:
        if len(prepared[name].cache.features) < args.sample_blocks:
            raise ValueError('抽取块数超过场景大小')
        evaluate(args, attr, prepared[name])
    print('A/B 已核对，启动发送端训练', flush=True)
    log = out/'loss.jsonl'
    if log.exists():
        log.write_text(''.join(log.read_text().splitlines(keepends=True)[:step]), encoding='utf8')
    with log.open('a', encoding='utf8') as stream:
        while True:
            if step and (step % args.validate_every == 0 or step == args.steps):
                validate(args, attr, prepared, sender, step)
            if step == args.steps:
                break
            if step % args.validate_every == 0:
                torch.cuda.reset_peak_memory_stats()
            name = NAMES[step % len(NAMES)]
            start = time.perf_counter()
            stats = train_step(sender, optimizer, prepared[name].cache, args.sample_blocks, rng)
            torch.cuda.synchronize()
            step += 1
            row = dict(step=step, scene=name, seconds=time.perf_counter()-start, **stats)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            stream.flush()
            if step == 1 or step % 50 == 0:
                print(f"{step}/{args.steps} {name} loss={stats['loss']:.6f} grad={stats['grad_norm']:.4f} "
                      f"{row['seconds']:.3f}s peak={torch.cuda.max_memory_reserved()//2**20} MiB", flush=True)
            check = step % args.validate_every == 0 or step == args.steps
            if step % 150 == 0 or check:
                state = dict(plan=plan, sender=sender.state_dict(), step=step,
                             optimizer=optimizer.state_dict(), rng=rng.get_state())
                save(latest, state)
                if check:
                    save(out/f'sender_{step:06}.pt', dict(plan=plan, sender=state['sender'], step=step))
    write(out/'complete.json', read(out/f'summary_{step:06}.json'))


if __name__ == '__main__':
    args = parser().parse_args()
    with stable_rasterization(512*2**20):
        run(args)
