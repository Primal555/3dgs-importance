"""双分支 q1 配对回放。按场景并行，比较相同倍率的逐点和块级恢复，以及局部共享方向。"""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from .block_direction import RATIO, BlockStretch, Segment, pool_frames
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_wire_calibration import Transmission
from .context_wire_experiment import receive, tiers
from .direction_distill_replay import NAMES, frozen_deliveries, packet_digest, real_views, render_paths
from .directional_power import project
from .displacement_evaluation import restore_context
from .displacement_experiment import base_args
from .known_direction_replay import Delivery, reconstruct
from .online_geometry_scene import decoded_scene
from .online_geometry_training import digest, load, read, write
from .paired_receiver import SNR, protect
from .paired_receiver_experiment import REFS, measured
from .sibling_geometry import BLOCK
from .spatial_protection import render_errors
from .stable_raster import stable_rasterization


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


def mixed_prefix(observed, base):
    """只替换实际收到的前 8 个复符号，保留其余两段和未发送位置的零。"""
    if observed.ndim != 2 or observed.shape[1] != 96 or base.shape != (len(observed), 16):
        raise ValueError('需要三档混合收包和同一批点的 q1 基础段')
    return torch.cat((base, observed[:, 16:]), dim=-1)


@torch.no_grad()
def mixed_delivery(args, geometry, prefix, scene, batch, spec):
    """按 B80 重算删点后的编码、邻居和坐标链路，独立核对三个增量段。"""
    state = load(args.mixed_checkpoint)
    attr = restore_context(state, {scene.name: scene.record}, torch.device(args.device), through=3)
    if attr.layer_config != prefix.layer_config:
        raise ValueError('混档信道结构与 q1 归档不一致')
    original = dict(prefix.named_parameters())
    for key, value in attr.named_parameters():
        if key.startswith(('semantic.', 'encoders.0.', 'decoders.0.', 'wire_repair.layers.0.',
                           'attribute_context.0.', 'neighbor.')) and not torch.equal(value, original[key]):
            raise ValueError(f'混档检查点的基础层已有变化：{key}')
    q = tiers(scene, 'b80', args.reference)
    fields = AllocationUses(scene, q, 3).fields
    tx = Transmission(attr, scene, q, batch, args.eval_chunk)
    _, rx = receive(geometry, attr, scene, tx, spec['geometry_draw'], fields)
    packet = tx.clean
    ids = tx.ids.cpu()
    if not torch.equal(q[scene.order][ids], packet.tiers.cpu()):
        raise ValueError('混档方向标签与保留点的交付顺序不一致')
    segments = [Segment.from_packet(packet.tiers, packet.counts, j) for j in (1, 2, 3)]
    if sum(k*len(seg.rows) for k, seg in zip((8, 16, 24), segments)) != fields['attributes']:
        raise ValueError('混档分段与实际符号数不一致')
    return attr, tx, rx, q, segments, fields, state['progress']['step']


@torch.no_grad()
def render_mixed(attr, scene, packet, rx, observations, views, chunk, signals, finite=False):
    channel = replace(rx, power=0.) if finite else rx
    raw = []
    for i, base in enumerate(signals):
        full = mixed_prefix(packet.received if finite else observations[i], base)
        raw.append(decoded_scene(attr, replace(packet, received=full), channel, chunk))
    return render_errors(raw, scene, views).tolist()


@torch.no_grad()
def evaluate_mixed(args, geometry, prefix, scene, batch, spec, directions, visible):
    """在 B80 中复用全 q1 的方向标签，全量重算删点后的编码、邻居和坐标链路。"""
    attr, tx, rx, q, segments, fields, step = mixed_delivery(args, geometry, prefix, scene, batch, spec)
    packet, ids = tx.clean, tx.ids.cpu()
    points = directions[ids]
    u = points.to(args.device)
    draws = spec['attribute_draws']
    observations = torch.stack([tx.draw(attr, seed).received for seed in draws])
    z = packet.received[:, :16]
    noise = observations[:, :, :16]-z
    views = [(cam, s.to(args.device), p.to(args.device))
             for cam, s, p in real_views(scene, spec['views'], args.device)]
    print(scene.name, 'B80', fields, flush=True)

    def measure(signals, finite=False):
        return render_mixed(attr, scene, packet, rx, observations, views, args.eval_chunk, signals, finite)

    errors = {'natural': measure(observations[:, :, :16])}
    clean = {'natural': measure(z[None], True)}
    audit = {}
    for label in ('block', 'local16'):
        frame = u if label == 'block' else pool_frames(
            points, visible[ids], segments[0].groups(16).cpu()).to(z.device)
        finite, estimated, ideal, audit[label] = replay(
            z, noise, float(rx.power)*.5, frame, u, segments[0])
        print(scene.name, label, audit[label], flush=True)
        errors[label] = measure(estimated)
        errors[label+'_ideal'] = measure(ideal)
        clean[label] = measure(finite, True)
    baseline = dict(natural=errors['natural'], finite=clean['natural'])
    results = {k: measured(v, clean[k.removesuffix('_ideal')], baseline) for k, v in errors.items()}
    return dict(scene=scene.name, draws=draws, views=list(spec['views']), references=REFS,
                tier_sha256=tier_hash(q), points_by_tier=q.long().bincount(minlength=4).tolist(),
                segment_counts=[s.counts.bincount(minlength=BLOCK+1).tolist() for s in segments],
                fields=fields, uses=sum(fields.values()), noise_power=float(rx.power),
                packet_hash=packet_digest(packet.received, observations-packet.received, rx),
                step=step, audit=audit, scores=results,
                mse=dict(finite=clean, awgn=errors), peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20)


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
    mixed = args.mixed_checkpoint is not None
    if mixed != (args.reference is not None) or (mixed and args.scene not in ('truck', 'playroom')):
        raise ValueError('混档回放需要三档权重以及 Truck 或 Playroom 的 B80 分配表')
    if mixed:
        plan.pop('legacy_target_percent')
        plan.update(version='q1_block_direction_b80_v1', direction_groups=[1, 16],
                    checkpoint_sha256=digest(args.mixed_checkpoint), layout='b80',
                    tiers_sha256=digest(args.reference/'test'/args.scene/'b80/frozen/tiers.npy'),
                    protected='全 q1 方向迁移到保留点，仅保护基础段，两个增强段保留原始收包')
    if (out/'plan.json').exists() and read(out/'plan.json') != plan:
        raise ValueError('当前场景已存在不同实验计划')
    write(out/'plan.json', plan)
    for geometry, attr, scene, tx, rx, spec, archive, u, visible in frozen_deliveries(
            args, old['hashes'], names=(args.scene,)):
        if mixed:
            result = evaluate_mixed(args, geometry, attr, scene, tx.batch, spec, u, visible)
        else:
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
    parser.add_argument('--mixed-checkpoint', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--eval-chunk', type=int, default=112)
    with stable_rasterization(512*2**20):
        run(parser.parse_args())
