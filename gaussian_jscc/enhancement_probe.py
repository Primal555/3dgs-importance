"""在冻结的 G2 收包上抽取完整交付块，保存独立视角的渲染雅可比探针。"""
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import torch

from .codeword_sensitivity import pixel_probes, pullback
from .data import Geometry
from .online_geometry_scene import decoded_scene, receiver_batches
from .online_geometry_training import read, write
from .progressive_power import transform
from .progressive_power_cache import arguments, delivery, freeze
from .stable_raster import stable_rasterization
from .value_experiment import save


def block_sample(counts, limit, seed):
    """随机抽取整块。块内顺序和最后一个短块均保留。"""
    counts = np.asarray(counts, dtype=np.int64)
    if limit < 1 or counts.ndim != 1 or not counts.size or np.any(counts <= 0):
        raise ValueError('需要有效的交付块')
    ids = np.sort(np.random.default_rng(seed).choice(len(counts), min(limit, len(counts)),
                                                    replace=False))
    offsets = np.r_[0, counts.cumsum()]
    rows = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in ids])
    return ids, rows


def heldout_folds(plan):
    """两次收包选用不同的噪声、视角和像素投影，允许双向交叉检验。"""
    views = plan['views']
    if len(set(views)) != len(views) or len(views) < 2 or len(set(plan['draws'][:2])) != 2:
        raise ValueError('需要两组独立观测')
    return [(draw, views[i::2]) for i, draw in enumerate(plan['draws'][:2])]


def probe_folder(out, audit, key):
    folder = audit/key
    if folder.resolve() == (out/key).resolve() or (folder/'complete.json').exists():
        raise ValueError('诊断输出会覆盖原始验证或已完成的采样')
    return folder


@torch.no_grad()
def project(attr, packet, rx, scene, cameras, rows, blocks, chunk, num, seed):
    """整场景渲染后才抽样。反传保留所有实际邻居和低档接收者。"""
    points = decoded_scene(attr, packet, rx, chunk)
    rng = torch.Generator(device=points.device).manual_seed(seed)
    probes = pixel_probes(points, cameras, scene, num, rng)[:, rows].contiguous()
    del points
    counts = packet.counts[blocks]
    sub = replace(packet, received=packet.received[rows], tiers=packet.tiers[rows], counts=counts)
    shared = replace(rx, gains=rx.gains[blocks], unit=rx.unit[rows])
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    out = torch.zeros(len(rows), num, sub.received.size(1), dtype=torch.float32)
    for sl, _, live, z, scales, q, xyz in receiver_batches(sub, shared, chunk, shared.unit):
        g = pullback(attr, z, scales, q, xyz, live, shared, geom, probes[:, sl])
        out[sl, :, :g.size(2)].copy_(g)
    if not torch.isfinite(out).all() or not out.abs().max() > 0:
        raise FloatingPointError('无有效渲染梯度')
    return out


@torch.no_grad()
def collect(args):
    if not args.coordinated or args.stage not in (2, 3) or args.probes < 1:
        raise ValueError('仅检查已训练的 q2、q3 方向协调组')
    key = Path(f'q{args.stage}') / 'eval' / args.scene / args.layout
    folder = probe_folder(args.out, args.audit, key)
    folder.mkdir(exist_ok=True, parents=True)
    archive = read(args.out / key / 'complete.json')['plan']
    start = time.monotonic()
    geo, attr, scene, config, specs, bank, plan = freeze(args, False)
    tx, rx, _ = delivery(args, geo, attr, scene, config, specs, plan)
    for k in ('version', 'prefix', 'base', 'checkpoint_step', 'ply', 'split', 'geometry',
              'scene', 'views', 'draws', 'tier_hash', 'segments', 'uses', 'snr_db', 'geometry_draw'):
        if plan[k] != archive[k]:
            raise ValueError(f'与既有验证记录不符，字段 {k}')
    raw = tx.clean
    device = raw.received.device
    seed = args.seed
    blocks, ids = block_sample(raw.counts, args.blocks, seed)
    rows = torch.as_tensor(ids, device=device)
    sent = transform(raw.received, raw.tiers, raw.counts, bank, None, args.chunk).cpu()
    variance = float(rx.power)*.5
    agenda = heldout_folds(plan)
    plan.update(blocks=len(blocks), total_blocks=len(raw.counts), seed=seed, probes=args.probes,
                folds=agenda, audit_chunk=args.chunk)
    write(folder/'plan.json', plan)
    saved = dict(counts=torch.as_tensor(raw.counts[blocks]), tiers=raw.tiers[rows].cpu(),
                 clean=raw.received[rows].cpu(), sent=sent[ids], variance=variance,
                 blocks=torch.from_numpy(blocks), plan=plan)
    save(folder/'blocks.pt', saved)
    lookup, _ = scene.views(selected=plan['views'])
    print(scene.name, args.layout, args.stage, 'blocks', len(blocks), 'points', len(ids),
          'start', round(time.monotonic()-start, 1), flush=True)
    for i, (draw, views) in enumerate(agenda):
        noise = tx.draw(attr, draw).received.sub_(raw.received)
        observation = noise.add_(sent.to(device))
        recovered = transform(observation, raw.tiers, raw.counts, bank, variance, args.chunk)
        batch = dict(observation=observation[rows].cpu(), recovered=recovered[rows].cpu())
        del observation, noise
        jacobian = project(attr, replace(raw, received=recovered), rx, scene,
                           [lookup[v] for v in views], rows, blocks, args.chunk, args.probes,
                           seed+37+i)
        del recovered
        save(folder/f'fold_{i}.pt', dict(**batch, jacobian=jacobian, draw=draw, views=views))
        del jacobian, batch
        print(scene.name, args.layout, 'fold', i, 'seconds', round(time.monotonic()-start, 1),
              'MiB', torch.cuda.max_memory_reserved()//2**20, flush=True)
    write(folder/'complete.json', dict(plan=plan, seconds=time.monotonic()-start))


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--layout', choices=('uniform', 'b80'), required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--blocks', type=int, default=1024)
    parser.add_argument('--probes', type=int, default=4)
    parser.add_argument('--sample-seed', type=int, default=20261228, dest='seed')
    settings = parser.parse_args()
    with stable_rasterization(512*2**20):
        collect(settings)
