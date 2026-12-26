"""训练共用方向网络，固定原有 q1 编解码器、功率倍率和逐块估幅。"""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from .block_direction import RATIO
from .direction_distill_replay import frozen_deliveries
from .direction_gram import training_factors, training_matrix
from .displacement_experiment import base_args
from .independent_direction import (
    CONDITION, LOCAL, SharedDirection, average_projector, common_basis, link_loss, pad_blocks)
from .mean_direction_model import VERSION as MEAN_VERSION, MeanDirection, mean_link_loss
from .mean_power import (GAIN_METRICS, JOINT_METRICS, VERSION as POWER_VERSION,
                         MeanPowerDirection, power_link_loss, training_ratio)
from .online_geometry_training import digest, read, write
from .paired_receiver import SNR, SIGMA, WIDTH
from .stable_raster import stable_rasterization
from .value_experiment import save


TRAIN = ('truck', 'playroom')
VERSION = 'q1_independent_direction_v1'
METRICS = ('sensitive_error_ratio', 'tx_teacher', 'rx_teacher', 'tx_rx', 'tx_common', 'grad_norm')
GRAM_METRICS = ('gram_error_ratio', *METRICS[1:-1], 'sensitive_error_ratio', 'mass_ratio',
                'sensitivity_coverage', 'grad_norm')


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'teacher', 'known-run'):
        parser.add_argument('--'+key, type=Path, required=True)
    return parser


def check_source(args, names):
    p = read(args.known_run/'plan.json')
    if p['version'] != 'q1_known_direction_v1' or p['snr_db'] != SNR or args.device != 'cuda':
        raise ValueError('需要双分支 q1 的 10 dB 方向归档和 CUDA')
    keys = ['layer_01.pt'] + [f'{n}/{f}' for n in names
                              for f in ('plan.json', 'directions.pt', 'fit.json', 'q1.json')]
    if any(digest(args.teacher/key) != p['hashes'][key] for key in keys):
        raise ValueError('方向训练参考与 q1 回放归档不一致')
    return {k: p['hashes'][k] for k in keys}


@torch.no_grad()
def training_data(args, hashes):
    scenes, matrices = [], []
    for _, _, scene, tx, _, spec, _, teacher, valid in frozen_deliveries(args, hashes, names=TRAIN):
        z, pkt = tx.clean.received, tx.clean
        if (scene.name not in TRAIN or not pkt.tiers.eq(1).all()
                or not torch.equal(tx.ids, torch.arange(len(z), device=z.device))):
            raise ValueError('训练要求两场景的全 q1 原始行序')
        u, visible = teacher.to(z.device), valid.to(z.device)
        matrices.append(average_projector(u, visible))
        code, live = pad_blocks(z, pkt.counts)
        target, _ = pad_blocks(u, pkt.counts)
        mask, _ = pad_blocks(visible, pkt.counts)
        data = (code, live, target, mask)
        if args.gram_dir is not None:
            gram = training_matrix(args.gram_dir/scene.name/'gram.pt', scene.name, hashes, spec,
                                   len(z), len(code), per_point=args.per_point_gram)
            padded, _ = pad_blocks(gram.to(z.device), pkt.counts)
            data += (padded,)
            if args.group_factor_dir is not None:
                data += (training_factors(args.group_factor_dir/scene.name/'factors.pt', scene.name,
                                          hashes, spec, gram, live),)
            del gram
        scenes.append((scene.name, data))
    if sorted(n for n, _ in scenes) != sorted(TRAIN):
        raise ValueError('训练场景不全')
    return dict(scenes), common_basis(matrices)


def run(args):
    joint = args.group_factor_dir is not None
    if joint and not args.learn_power:
        raise ValueError('组内联合响应实验需要启用动态倍率')
    if args.learn_power and not args.mean_direction:
        raise ValueError('分组功率实验需启用均值方向网络')
    if args.mean_direction and not args.per_point_gram:
        raise ValueError('均值方向实验沿用逐高斯归一化的训练矩阵')
    if args.per_point_gram and args.gram_dir is None:
        raise ValueError('逐高斯归一化需要 --gram-dir 指定完整训练矩阵')
    if (args.steps < 2 or args.steps % len(TRAIN) or args.sample_blocks < 1
            or not 0 < args.lr < math.inf or args.save_every < 1):
        raise ValueError('要求正批量、学习率和保存周期，两个场景等次数更新')
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    hashes = check_source(args, TRAIN)
    plan = dict(version=VERSION, training=list(TRAIN), held_out='bonsai', hashes=hashes,
                seed=args.seed, steps=args.steps, sample_blocks=args.sample_blocks, lr=args.lr,
                snr_db=SNR, relative_amplitude=RATIO, local=LOCAL, condition=CONDITION,
                inputs='本端 q1 码字，实际块长，本端噪声方差',
                loss='各有效点的带噪恢复误差投影到训练雅可比前四方向，以未保护噪声期望归一化',
                selection='预定末步，验证相机和留出场景不参与方向训练')
    metrics = METRICS
    if args.gram_dir is not None:
        metrics = GRAM_METRICS
        grams = {}
        for name in TRAIN:
            path = args.gram_dir/name/'gram.pt'
            grams[name] = digest(path)
            if grams[name] != read(path.with_suffix('.json'))['sha256']:
                raise ValueError(f'{name} 训练矩阵校验失败')
        plan.update(grams=grams, loss='逐高斯 16×16 渲染二次误差，固定场景总迹归一化，两个场景等频')
        if args.per_point_gram:
            plan.update(per_point_gram=True,
                        loss='逐高斯 16×16 渲染二次误差，正迹点按各自的迹归一化，两个场景等频')
    if args.mean_direction:
        plan.update(version=MEAN_VERSION, condition=WIDTH,
                    inputs='本端各组的 16 维均值、实际组长和本端噪声方差',
                    protection='均值使用固定公共方向，差异使用每组独立推断的四维方向，整块保持总能量',
                    diagnostics='方向相似度按差异方向统计，敏感度覆盖率计入均值方向和各组实际行数')
    if args.learn_power:
        metrics = (*GRAM_METRICS[:-1], *GAIN_METRICS, 'grad_norm')
        plan.update(version=POWER_VERSION, gain='组均值和初始化使用原倍率，组内差异学习 1+softplus 相对幅度',
                    calibration='末步仅用两个训练场景的平均幅度作统一倍率回放')
    if joint:
        factors = {}
        for name in TRAIN:
            path = args.group_factor_dir/name/'factors.pt'
            factors[name] = digest(path)
            if factors[name] != read(path.with_suffix('.json'))['sha256']:
                raise ValueError(f'{name} 训练响应校验失败')
        metrics = (*metrics[:-1], *JOINT_METRICS, 'gain_grad_norm', 'direction_grad_norm', 'grad_norm')
        plan.update(group_factors=factors,
                    loss='逐点沿用原迹归一化，在每个物理块的 16 点组内累加同一探针响应后平方，两个场景等频')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'plan.json').exists():
        raise ValueError('训练输出目录已占用')
    write(out/'plan.json', plan)
    data, basis = training_data(args, hashes)
    if any(len(x[0]) < args.sample_blocks for x in data.values()):
        raise ValueError('训练块数超过现有场景')
    network, objective = (MeanDirection, mean_link_loss) if args.mean_direction else (SharedDirection, link_loss)
    if args.learn_power:
        network, objective = MeanPowerDirection, power_link_loss
    net = network(basis.cpu()).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=.001, fused=True)
    rng = torch.Generator(device=args.device).manual_seed(80600000+args.seed)
    start = time.monotonic()
    sums = []
    with (out/'metrics.jsonl').open('x', encoding='utf8') as fp:
        for i in range(args.steps):
            name = TRAIN[i % len(TRAIN)]
            src = data[name]
            ix = torch.randperm(len(src[0]), device=args.device, generator=rng)[:args.sample_blocks]
            inputs = tuple(x.index_select(0, ix) if joint else x[ix] for x in src)
            eps = torch.randn(inputs[0].shape, device=args.device, generator=rng)*SIGMA
            opt.zero_grad(set_to_none=True)
            kwargs = {'factors': inputs[5]} if joint else {}
            loss, scores = objective(net, *inputs[:4], eps, SIGMA**2,
                                     gram=inputs[4] if args.gram_dir is not None else None, **kwargs)
            loss.backward()
            norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in net.parameters()]))
            if joint:
                heads = [torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in head.parameters()]))
                         for head in (net.gain, net.local)]
                scores = torch.cat((scores, torch.stack(heads)))
            sums.append(torch.cat((scores, norm[None])))
            step = i+1
            if step == 2 or step % 100 == 0 or step % args.save_every == 0 or step == args.steps:
                stats = torch.stack(sums)
                if not torch.isfinite(stats).all():
                    raise FloatingPointError(f'第 {step} 步前出现非有限损失或梯度')
                row = dict(step=step, mean_of=len(sums), seconds=round(time.monotonic()-start, 2),
                           peak_mib=torch.cuda.max_memory_allocated()//2**20,
                           **dict(zip(metrics, stats.mean(0).tolist(), strict=True)))
                if args.gram_dir is not None:
                    row.update(max_grad_norm=float(stats[:, -1].max()), max_mass_ratio=float(stats[:, 6].max()),
                               min_mass_ratio=float(stats[:, 6].min()))
                print(json.dumps(row), file=fp, flush=True)
                print(step, row['seconds'], row['peak_mib'], *(round(row[m], 5) for m in metrics), flush=True)
                sums.clear()
            opt.step()
            if step % args.save_every == 0 or step == args.steps:
                ck = dict(plan=plan, step=step, model=net.state_dict())
                if args.learn_power and step == args.steps:
                    ck['training_ratio'] = training_ratio(net, data, args.sample_blocks)
                save(out/('final.pt' if step == args.steps else f'step_{step:06}.pt'), ck)


if __name__ == '__main__':
    p = arguments()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=2400)
    p.add_argument('--save-every', type=int, default=600)
    p.add_argument('--sample-blocks', type=int, default=384)
    p.add_argument('--lr', type=float, default=.0008)
    p.add_argument('--gram-dir', type=Path, help='使用训练视角的逐点完整渲染矩阵')
    p.add_argument('--per-point-gram', action='store_true', help='对有响应的高斯等权，保留各自的方向强弱')
    p.add_argument('--mean-direction', action='store_true', help='用两端各自的组均值推断组内差异的保护方向')
    p.add_argument('--learn-power', action='store_true', help='同时学习每组差异的保护倍率')
    p.add_argument('--group-factor-dir', type=Path, help='使用同一批训练探针的组内联合误差学习方向与倍率')
    with stable_rasterization(512*2**20):
        run(p.parse_args())
