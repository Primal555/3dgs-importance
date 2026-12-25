"""在冻结 q1 上学习还原高质量方向保护，按同一组实际收包评估渲染收益。"""
import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from statistics import fmean
import time

import torch

from .context_wire_experiment import receive
from .direction_distill_replay import (
    NAMES, check_baseline, frozen_deliveries, packet_digest, paired_result, real_views, render_paths)
from .directional_power import project
from .displacement_experiment import base_args
from .online_geometry_scene import BLOCK
from .online_geometry_training import digest, load, read, write
from .paired_receiver import (
    SIGMA, SNR, WIDTH, Protection, ProtectionReceiver, balanced_backward, pair_losses,
    protect, received_context)
from .spatial_protection import SCAN_PERCENT
from .stable_raster import stable_rasterization
from .value_experiment import save


TRAIN_GEOMETRIES = 3
REFS = ('source', 'photo')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    base_args(p)
    for name in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'teacher'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--steps', type=int, default=3600)
    p.add_argument('--validate-every', type=int, default=600)
    p.add_argument('--sample-blocks', type=int, default=512)
    p.add_argument('--eval-chunk', type=int, default=96, help='每个噪声试次同时解码的块数')
    p.add_argument('--memory-fraction', type=float, default=.93)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=3.e-4)
    p.add_argument('--resume', action='store_true')
    return p


def schedule(index):
    """每个场景遍历所有强度与几何收包的组合，训练噪声独立刷新。"""
    visit, scene = divmod(index, len(NAMES))
    epoch, arm = divmod(visit, len(SCAN_PERCENT))
    return NAMES[scene], SCAN_PERCENT[arm], (epoch+arm) % TRAIN_GEOMETRIES


def geometry_draws(name):
    return [670000000+NAMES.index(name)*1000000+8192*i for i in range(TRAIN_GEOMETRIES)]


def make_plan(args):
    cycle = len(NAMES)*len(SCAN_PERCENT)*TRAIN_GEOMETRIES
    if (args.device != 'cuda' or not 0 < args.memory_fraction <= 1 or not 0 < args.lr < math.inf
            or min(args.sample_blocks, args.steps, args.validate_every, args.eval_chunk) < 1
            or args.steps % cycle or args.validate_every % (len(NAMES)*len(SCAN_PERCENT))):
        raise ValueError(f'需要 CUDA、正数批量和均衡的场景轮换，总步数应为 {cycle} 的整数倍')
    paths = ['layer_01.pt'] + [s+'/'+file for s in NAMES
                               for file in ('directions.pt', 'plan.json', 'q1.json', 'fit.json')]
    return dict(version='q1_paired_receiver_v1', hashes={k: digest(args.teacher/k) for k in paths},
                steps=args.steps, scenes=list(NAMES), snr_db=SNR, seed=args.seed, lr=args.lr,
                sample_blocks=args.sample_blocks, validate_every=args.validate_every,
                geometry_draws={s: geometry_draws(s) for s in NAMES},
                receiver_inputs=['one observation', 'received XYZ neighborhood',
                                 'received block gain', 'estimated noise std'],
                training='only ProtectionReceiver, paired AWGN plus finite, equal full gradient norms every step',
                protection='frozen local four-direction transfer, same independent limits as distillation B',
                target_percent=list(SCAN_PERCENT), visible_fallback='archived random frame on unresponsive points',
                selection='fixed last update, render validation only',
                cost='complex uses per delivery, q1=8, actual geometry JSCC and gain streams, no direction stream',
                oracle='offline inverse with free direction and gains, diagnostic reference only')


def blocks(x):
    """按实际收包顺序恢复块边界，最后一块的空槽保持为零。"""
    if len(x) % BLOCK:
        x = torch.cat((x, x.new_zeros((-len(x) % BLOCK, *x.shape[1:]))))
    return x.view(-1, BLOCK, *x.shape[1:])


@dataclass
class ReceiverScene:
    scene: object
    tx: object
    rx: object
    views: list
    view_names: tuple
    archive: dict
    noise: torch.Tensor
    draws: tuple
    packet_hash: str
    clean: torch.Tensor
    basis: torch.Tensor
    protected: dict
    training: list
    validation: object
    transfer: dict


@torch.no_grad()
def prepare(args, plan):
    prepared = {}
    for geometry, attr, scene, tx, rx, spec, archive, directions, visible in frozen_deliveries(args, plan['hashes']):
        name, n = scene.name, len(scene.raw)
        if any(m.training or any(v.requires_grad for v in m.parameters()) for m in (attr, geometry)):
            raise ValueError('原始收发模型必须冻结')
        z = tx.clean.received
        if (z.shape != (n, WIDTH) or not tx.clean.tiers.eq(1).all() or tx.clean.attribute_uses != n*8
                or not torch.equal(tx.ids, torch.arange(n, device=z.device))
                or scene.blocks < args.sample_blocks):
            raise ValueError('本轮要求完整 q1 顺序与足够的采样块')
        u = directions.to(z.device)
        protected, transfer = {}, {}
        for pct in SCAN_PERCENT:
            wave, transfer[pct] = protect(z, u, pct)
            protected[pct] = Protection(*(blocks(t) for t in wave))
        draws = tuple(spec['attribute_draws'])
        eps = torch.stack([tx.draw(attr, seed).received-z for seed in draws])
        training = []
        for seed in plan['geometry_draws'][name]:
            if seed in (spec['geometry_draw'], *draws, *spec['pilot_draws']):
                raise ValueError('训练收包与验证种子冲突')
            _, train_rx = receive(geometry, attr, scene, tx, seed, archive['fields'])
            ctx = received_context(attr, train_rx, n, args.eval_chunk)
            training.append((ctx, math.sqrt(train_rx.power*.5)))
            del train_rx
        ctx = received_context(attr, rx, n, args.eval_chunk)
        counts = torch.as_tensor(tx.clean.counts, device=z.device)
        if not torch.equal(ctx.live.sum(1), counts):
            raise ValueError('q1 顺序与接收几何掩码不同')
        views = real_views(scene, spec['views'], args.device)
        names = tuple(spec['views'])
        if tuple(Path(c.photo_path).stem for c, _, _ in views) != names:
            raise ValueError(f'{name} 接收端验证相机和归档视角顺序不一致')
        prepared[name] = ReceiverScene(scene, tx, rx, views, names, archive, eps, draws, packet_digest(z, eps, rx),
                                       blocks(z), blocks(u), protected, training, ctx, transfer)
        print(f'{name} {n} Gaussians, {archive["uses"]} complex uses, transfer % {transfer}, '
              f'GPU {torch.cuda.memory_allocated()//2**20} MiB', flush=True)
    if set(prepared) != set(NAMES):
        raise ValueError('缺少 q1 配对训练场景')
    return attr, prepared


def train_step(model, optimizer, data, pct, draw, count, rng):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    ctx, sigma = data.training[draw]
    ids = torch.randperm(len(data.clean), device=data.clean.device, generator=rng)[:count]
    c = ctx.select(ids)
    z = data.clean[ids]
    noise = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=rng)*SIGMA
    noise.masked_fill_(~c.live[..., None], 0.)
    signal, diff, center, finite = pair_losses(
        model, c, sigma, z, data.protected[pct].select(ids), data.basis[ids], noise)
    stats = balanced_backward(signal, diff, model.parameters())
    stats.update(center=center, finite=finite, noise=diff.detach(), signal=signal.detach(),
                 grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(), math.inf, error_if_nonfinite=True))
    values = torch.stack(list(stats.values())).tolist()
    if not all(map(math.isfinite, values)):
        raise FloatingPointError('接收监督损失或梯度出现非有限值')
    optimizer.step()
    return dict(zip(stats, values))


def quality(errors):
    """每个验证相机、噪声试次先独立算 PSNR，后取平均。"""
    mse = torch.as_tensor(errors, dtype=torch.float64, device='cpu')
    if mse.ndim != 3 or mse.shape[-1] != 2 or not torch.isfinite(mse).all() or (mse <= 0).any():
        raise ValueError('验证 MSE 无效')
    return (-10*mse.log10()).mean((0, 1)).tolist()


def measured(awgn, finite, baseline):
    result = {}
    a, f = quality(awgn), quality(finite)
    ref_a, ref_f = quality(baseline['natural']), quality(baseline['finite'])
    for i, key in enumerate(REFS):
        result[key] = dict(awgn=a[i], finite=f[i], gap=f[i]-a[i],
                           delta_db=a[i]-ref_a[i], finite_delta_db=f[i]-ref_f[i])
    return result


@torch.no_grad()
def replay(data, pct, chunk, receiver=None):
    """送入原修复层之前的 I/Q。理想逆仅作参照，实际网络只见单份收包。"""
    n = len(data.tx.clean.received)
    wave = data.protected[pct]
    count = len(data.noise)
    eps = torch.stack([blocks(x) for x in data.noise])
    sigma = math.sqrt(data.rx.power*.5)
    conditions = eps.new_tensor([0.] + [sigma]*count)
    z = data.clean
    delivered = eps.new_empty((count+1, *z.shape))
    sums = []
    for i in range(0, len(z), chunk):
        sl = slice(i, i+chunk)
        noise = eps[:, sl]
        u = data.basis[sl]
        packet = wave.select(sl)
        if receiver is None:
            delivered[0, sl] = z[sl]
            delivered[1:, sl] = z[sl] + packet.undo_noise(noise, u)
        else:
            obs = torch.cat((packet.sent[None], packet.sent[None]+noise))
            delivered[:, sl] = receiver(obs, data.validation.select(sl), conditions)
        error = delivered[1:, sl]-z[sl]
        before = project(noise, u).square().sum()
        after = project(error, u).square().sum()
        sums.append(torch.stack([noise.square().sum(), error.square().sum(), before, after,
                                 (delivered[0, sl]-z[sl]).square().sum(), z[sl].square().sum()]))
    total, restored, before, after, offset, power = torch.stack(sums).double().sum(0).tolist()
    stats = dict(sensitive_error_ratio=after/before, overall_error_ratio=restored/total,
                 finite_relative_error=offset/power)
    return delivered.flatten(1, 2)[:, :n], stats


@torch.no_grad()
def reference(args, attr, data):
    path = args.out/data.scene.name/'reference.json'
    if path.exists():
        return paired_result(path, data)
    natural = data.tx.clean.received
    waves = dict(natural=natural+data.noise)
    audit = {}
    for pct in SCAN_PERCENT:
        ideal, audit[str(pct)] = replay(data, pct, args.eval_chunk*2)
        waves[str(pct)] = ideal[1:]
    errors = render_paths(attr, data, waves, args.eval_chunk)
    del waves, ideal
    check = check_baseline(attr, data, errors, args.eval_chunk)
    # 历史 zero 仍用 10 dB 修复条件，本实验的有限无噪声显式关闭属性修复。
    fixed = replace(data, rx=replace(data.rx, power=0.), noise=data.noise[:1])
    errors.update(render_paths(attr, fixed, dict(finite=natural[None]), args.eval_chunk*2))
    result = dict(packet_hash=data.packet_hash, draws=data.draws, views=data.view_names,
                  fields=data.archive['fields'], uses=data.archive['uses'], transfer=data.transfer,
                  references=REFS, replay_check=check, mse=errors, signal=audit,
                  ideal={str(k): measured(errors[str(k)], errors['finite'], errors) for k in SCAN_PERCENT})
    write(path, result)
    return result


@torch.no_grad()
def evaluate(args, attr, data, receiver, step):
    path = args.out/data.scene.name/f'step_{step:06}.json'
    if path.exists():
        return paired_result(path, data)
    ref = reference(args, attr, data)
    finite, noisy, audit = {}, {}, {}
    for pct in SCAN_PERCENT:
        k = str(pct)
        out, audit[k] = replay(data, pct, args.eval_chunk*2, receiver)
        finite[k], noisy[k] = out[:1], out[1:]
    awgn_mse = render_paths(attr, data, noisy, args.eval_chunk)
    fixed = replace(data, rx=replace(data.rx, power=0.), noise=data.noise[:1])
    finite_mse = render_paths(attr, fixed, finite, args.eval_chunk*2)
    result = dict(step=step, scene=data.scene.name, packet_hash=data.packet_hash,
                  references=REFS, uses=ref['uses'], fields=ref['fields'], signal=audit,
                  mse=dict(finite=finite_mse, awgn=awgn_mse), scores={})
    for k in noisy:
        row = measured(awgn_mse[k], finite_mse[k], ref['mse'])
        for name in REFS:
            row[name]['ideal_delta_db'] = ref['ideal'][k][name]['delta_db']
        result['scores'][k] = row
        print(f"{data.scene.name} step {step}, {k}% photo {row['photo']['awgn']:.4f} "
              f"gain {row['photo']['delta_db']:+.4f} dB, ideal {row['photo']['ideal_delta_db']:+.4f}, "
              f"finite {row['photo']['finite_delta_db']:+.4f}, source {row['source']['delta_db']:+.4f}",
              flush=True)
    write(path, result)
    return result


def summarize(rows, step):
    avg = {}
    for pct in SCAN_PERCENT:
        k = str(pct)
        avg[k] = {}
        for ref in REFS:
            stats = [row['scores'][k][ref] for row in rows]
            summary = {field: fmean(r[field] for r in stats) for field in stats[0]}
            ideal = summary['ideal_delta_db']
            summary['retained_fraction'] = summary['delta_db']/ideal if ideal > 0 else None
            avg[k][ref] = summary
    return dict(step=step, scenes=[r['scene'] for r in rows], average=avg)


def validate(args, attr, prepared, model, step):
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for name in NAMES:
        retry = True
        while retry:
            retry = False
            try:
                rows.append(evaluate(args, attr, prepared[name], model, step))
            except torch.cuda.OutOfMemoryError:
                if args.eval_chunk <= 16:
                    raise
                args.eval_chunk = max(16, args.eval_chunk//2)
                retry = True
            # 等异常栈释放临时张量后再清理显存池。
            if retry:
                torch.cuda.empty_cache()
                print(f'验证改用每试次 {args.eval_chunk} 块，重放原收包', flush=True)
    stats = summarize(rows, step)
    stats.update(eval_chunk=args.eval_chunk, peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20)
    write(args.out/f'summary_{step:06}.json', stats)
    print(f'验证 {step} 三场景等权平均', stats['average'], flush=True)
    return stats


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    plan = make_plan(args)
    if (out/'plan.json').exists():
        if not args.resume or read(out/'plan.json') != plan:
            raise ValueError('续训需要相同的方向、冻结权重和训练配置')
        if (out/'complete.json').exists():
            return
    else:
        write(out/'plan.json', plan)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    model = ProtectionReceiver().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = torch.Generator(device=args.device).manual_seed(args.seed+47)
    latest = out/'latest.pt'
    step = 0
    saved = None
    if latest.exists():
        saved = load(latest)
        if saved['plan'] != plan:
            raise ValueError('续训存档与训练计划不符')
        model.load_state_dict(saved['receiver'])
        opt.load_state_dict(saved['optimizer'])
        step = saved['step']
    attr, prepared = prepare(args, plan)
    hashes = {name: data.packet_hash for name, data in prepared.items()}
    if saved is not None:
        if hashes != saved['packets']:
            raise ValueError('恢复后验证信道收包发生变化')
        rng.set_state(saved['rng'])
    log = out/'metrics.jsonl'
    lines = log.read_text(encoding='utf8').splitlines(keepends=True) if log.exists() else []
    if len(lines) < step:
        raise ValueError('训练记录少于存档步数')
    log.write_text(''.join(lines[:step]), encoding='utf8')

    def checkpoint():
        state = dict(step=step, receiver=model.state_dict(), plan=plan, packets=hashes)
        save(latest, dict(state, rng=rng.get_state(), optimizer=opt.state_dict()))
        if step and (step == args.steps or step % args.validate_every == 0):
            save(out/f'receiver_{step:06}.pt', state)

    print(f'接收端训练，起点 {step}，每步 {args.sample_blocks} 块，'
          f'GPU 缓存 {torch.cuda.memory_allocated()//2**20} MiB', flush=True)
    if not step:
        checkpoint()
    torch.cuda.reset_peak_memory_stats()
    with log.open('a', encoding='utf8') as stream:
        while True:
            if step and (step % args.validate_every == 0 or step == args.steps):
                summary = validate(args, attr, prepared, model, step)
                torch.cuda.reset_peak_memory_stats()
            if step == args.steps:
                break
            name, pct, draw = schedule(step)
            start = time.perf_counter()
            stats = train_step(model, opt, prepared[name], pct, draw, args.sample_blocks, rng)
            torch.cuda.synchronize()
            step += 1
            row = dict(step=step, scene=name, percent=pct, geometry_draw=plan['geometry_draws'][name][draw],
                       seconds=time.perf_counter()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20, **stats)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            stream.flush()
            if step <= 6 or step % 50 == 0:
                print(f"{step}/{args.steps} {name} {pct}% signal={row['signal']:.5f} "
                      f"noise={row['noise']:.5f} finite={row['finite']:.5f} cos={row['grad_cos']:.4f} "
                      f"{row['seconds']:.3f}s peak={row['peak_allocated_mib']}/{row['peak_reserved_mib']} MiB",
                      flush=True)
            if step % 150 == 0 or step % args.validate_every == 0 or step == args.steps:
                checkpoint()
    write(out/'complete.json', summary)


if __name__ == '__main__':
    with stable_rasterization(512*2**20):
        run(parser().parse_args())
