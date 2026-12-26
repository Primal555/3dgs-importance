"""双分支 q1 配对回放。按场景并行，比较相同倍率的逐点和块级恢复，以及局部共享方向。"""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from .block_direction import BlockStretch, Segment, pool_frames
from .direction_distill_replay import NAMES, frozen_deliveries, packet_digest, real_views, render_paths
from .directional_power import project
from .displacement_experiment import base_args
from .known_direction_replay import Delivery, reconstruct
from .online_geometry_training import digest, read, write
from .paired_receiver import SNR, protect
from .paired_receiver_experiment import REFS, measured
from .sibling_geometry import BLOCK
from .stable_raster import stable_rasterization


RATIO = 4/3


def energy_by_group(x, segment):
    return x.new_zeros(len(segment.counts), dtype=torch.float64).index_add_(
        0, segment.ids, x.double().square().sum(-1))


@torch.no_grad()
def replay(z, noise, variance, frame, teacher, segment):
    """真实尺度只在估计完成后用于诊断。所有试次独立接收。"""
    layer = BlockStretch(segment, frame, RATIO)
    sent, exact = layer.send(z)
    finite, _ = layer.receive(sent, 0.)
    before = energy_by_group(z, segment)
    after = energy_by_group(sent, segment)
    peak = ((before-after).abs()/before.clamp_min(1.e-30)).max()
    if not torch.isfinite(peak) or peak > 2.e-6 or not torch.allclose(finite, z, atol=2.e-6, rtol=2.e-6):
        raise ValueError('分组能量守恒或有限无噪声还原失败')
    total = before.sum()

    def moved(u):
        return (project(sent, u).double().square().sum()-project(z, u).double().square().sum())/total

    estimated = torch.empty_like(noise)
    ideal = torch.empty_like(noise)
    axis = torch.nn.functional.normalize(project(z, teacher), dim=-1)

    def radial(x):
        return (x*axis).sum(-1).double().square().sum()

    records = []
    for i, eps in enumerate(noise):
        obs = sent+eps
        decoded, scale = layer.receive(obs, variance)
        estimated[i] = decoded
        raw = obs.double()
        ideal[i] = (raw+(1/RATIO-1)*project(raw, layer.frame))*exact[segment.ids, None]
        records.append(torch.stack([(scale/exact-1).square().mean(), radial(eps),
                                    radial(decoded-z), radial(ideal[i]-z)]))
    mse, base, current, oracle = torch.stack(records).mean(0)
    audit = dict(peak_group_energy_error=float(peak), finite_max_abs=float((finite-z).abs().max()),
                 protected_change_pct=float(100*moved(frame)), teacher_change_pct=float(100*moved(teacher)),
                 relative_scale_rmse=float(mse.sqrt()), radial_noise_ratio=float(current/base),
                 ideal_radial_noise_ratio=float(oracle/base))
    return finite[None], estimated, ideal, audit


@torch.no_grad()
def evaluate(args, attr, scene, tx, rx, spec, archive, directions, visible):
    z = tx.clean.received
    packet = tx.clean
    blocks = Segment.from_packet(packet.tiers, packet.counts, 1)
    if (not packet.tiers.eq(1).all() or packet.attribute_uses != 8*len(z)
            or not torch.equal(tx.ids, blocks.rows)):
        raise ValueError('需要按原始 Morton 行号排列的完整 q1')
    per_point = Segment(blocks.rows, torch.ones_like(blocks.rows), blocks.rows)
    u = directions.to(z.device)
    draws = spec['attribute_draws']
    noise = torch.stack([tx.draw(attr, seed).received-z for seed in draws])
    views = real_views(scene, spec['views'], args.device)
    data = Delivery(scene, tx, rx, views, noise, packet_digest(z, noise, rx))
    prev = read(args.known_run/scene.name/'known_direction.json')
    if (prev['views'] != [Path(cam.photo_path).stem for cam, _, _ in views] or prev['draws'] != draws
            or prev['fields'] != archive['fields'] or prev['uses'] != archive['uses']
            or tuple(prev['references']) != REFS):
        raise ValueError('历史验证视角、试次或交付成本不一致')

    # 复现原方案的逐点目标转移量，分开度量固定倍率与块级恢复的影响。
    old, actual = protect(z, u, 12)
    original, old_stats = reconstruct(z, u, noise, 12, old)
    old_stats['actual_percent'] = actual
    audit = {'legacy': old_stats}
    finite = {'natural': z[None], 'legacy': original[:1]}
    noisy = {'natural': z[None]+noise, 'legacy': original[1:],
             'legacy_ideal': z[None]+old.undo_noise(noise, u)}
    del old, original
    errors = {}
    for label, size in [('point', 1), ('block', 1), ('local16', 16), ('local256', BLOCK)]:
        if size == 1:
            frame = u
        else:
            # CPU 上分解 16×16 的矩阵。完整组只生成一套方向，各点共同使用。
            frame = pool_frames(directions, visible, blocks.groups(size).cpu()).to(z.device)
        grouping = per_point if label == 'point' else blocks
        finite[label], noisy[label], noisy[label+'_ideal'], audit[label] = replay(
            z, noise, float(rx.power)*.5, frame, u, grouping)
        print(scene.name, label, audit[label], flush=True)
        # 复用同一批解码和相机，及时释放整场输出。
        if label in ('point', 'local256'):
            errors.update(render_paths(attr, data, noisy, args.eval_chunk))
            noisy.clear()
    clean_data = replace(data, rx=replace(rx, power=0.), noise=noise[:1])
    clean = render_paths(attr, clean_data, finite, args.eval_chunk)
    baseline = dict(natural=errors['natural'], finite=clean['natural'])
    results = {key: measured(err, clean[key.removesuffix('_ideal')], baseline)
               for key, err in errors.items()}
    # 逐视角核对归档漂移，实际差值均以本次同一批收包为准。
    drift = {}
    for name, old_key in [('natural', 'natural'), ('legacy', '12'), ('legacy_ideal', 'ideal_12')]:
        current = torch.tensor(errors[name], dtype=torch.float64)
        archived = torch.tensor(prev['mse']['awgn'][old_key], dtype=torch.float64)
        drift[name] = float((10*(current/archived).log10()).abs().max())
    return dict(scene=scene.name, packet_hash=data.packet_hash, draws=draws, views=prev['views'],
                references=REFS, uses=archive['uses'], fields=archive['fields'], noise_power=float(rx.power),
                audit=audit, archive_max_abs_db=drift, scores=results, mse=dict(finite=clean, awgn=errors),
                peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20)


def run(args):
    old = read(args.known_run/'plan.json')
    if (old['version'] != 'q1_known_direction_v1' or old['snr_db'] != SNR
            or 12 not in old['target_percent'] or args.scene not in old['scenes']
            or args.device != 'cuda' or args.eval_chunk < 1):
        raise ValueError('需要原双分支 q1 的方向回放记录、CUDA 和正数批量')
    for key, value in old['hashes'].items():
        if key.startswith(args.scene+'/') or key == 'layer_01.pt':
            if digest(args.teacher/key) != value:
                raise ValueError(f'权重或方向归档变化 {key}')
    torch.manual_seed(old['seed'])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out/args.scene
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(version='q1_block_direction_v1', scene=args.scene, hashes=old['hashes'],
                known_run=str(args.known_run.resolve()), seed=old['seed'], snr_db=SNR,
                relative_amplitude=RATIO, block=BLOCK, direction_groups=[1, 16, BLOCK],
                legacy_target_percent=12, eval_chunk=args.eval_chunk,
                receiver='离线已知保护方向，单份观测扣除预计噪声能量，ideal 使用真实缩放',
                cost='沿用实际 JSCC 复信道使用次数，方向、块长与正档序列视为已知')
    if (out/'plan.json').exists() and read(out/'plan.json') != plan:
        raise ValueError('当前场景已存在不同实验计划')
    write(out/'plan.json', plan)
    for _, attr, scene, tx, rx, spec, archive, u, visible in frozen_deliveries(
            args, old['hashes'], names=(args.scene,)):
        result = evaluate(args, attr, scene, tx, rx, spec, archive, u, visible)
        write(out/'complete.json', result)
        for key, row in result['scores'].items():
            print(scene.name, key, 'source/photo delta dB', *(round(row[r]['delta_db'], 5) for r in REFS),
                  flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for name in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'teacher', 'known-run'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--scene', choices=NAMES, required=True)
    parser.add_argument('--eval-chunk', type=int, default=112)
    with stable_rasterization(512*2**20):
        run(parser.parse_args())
