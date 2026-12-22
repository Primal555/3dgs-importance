"""同一块内的两个候选状态，测量实际码字间距和冻结接收器的逐档恢复。"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from .center_full_link import gain_signal
from .codeword_pairs import FIELDS, RenderPairs, check_memory, paired_blocks, scene_data
from .context_curve_experiment import SCENES
from .data import Geometry, to_raw
from .displacement_evaluation import restore_attribute_state
from .displacement_experiment import base_args
from .online_geometry_scene import BLOCK, encode_block_batch
from .online_geometry_training import digest, load, read, write
from .progressive_attribute_channel import THREE_FAMILY, THREE_RATES
from .value_experiment import codec


def binary_error(distance_sq, snr=10.):
    """等先验、两种确定发送波形、实维噪声方差 N0/2 下的最优二选一错误率。"""
    return .5 * torch.erfc(.5 * torch.sqrt(distance_sq * 10**(snr/10)))


def signal_energy(a, b, slot, gain_a, gain_b):
    # 只有属性波形和三份增益波形随候选状态变化。坐标、量程及布局相同。
    per_point = (b-a).square().sum(-1)
    own = per_point.gather(1, slot[:, None]).squeeze(1)
    other = per_point.scatter(1, slot[:, None], 0.).sum(1)
    gain = 3*(gain_b-gain_a).square().sum((1, 2))
    return own, other, gain


def error(pred, a, b, field):
    def dist(x, y):
        x, y = x[..., FIELDS[field]], y[..., FIELDS[field]]
        if field == 'opacity':
            x, y = x.sigmoid(), y.sigmoid()
        if field == 'rotation':
            return torch.minimum((x-y).square().sum(-1), (x+y).square().sum(-1))
        return (x-y).square().sum(-1)
    diff = dist(pred, a)-dist(pred, b)
    return (diff > 0).float() + .5*(diff == 0).float()


def space(z, slot):
    x = z.flatten(0, 1)
    u = x-x.mean(0)
    cov = u.T @ u / (len(x)-1)
    v = torch.linalg.eigvalsh(cov).clamp_min(0.)
    anchors = z[torch.arange(len(z)), slot]
    d = (z-anchors[:, None]).norm(dim=-1).scatter(1, slot[:, None], torch.inf)
    p = x.square().sum(-1)/(x.size(-1)//2)
    return dict(real_dims=len(v), participation_rank=float(v.sum().square()/v.square().sum()),
                power=float(p.mean()), point_power_p10_p50_p90=torch.quantile(p, p.new_tensor([.1, .5, .9])).tolist(),
                neighbor_distance_median=float(d.amin(1).median()))


def send(attr, scene, raw, tier, batch):
    zs, gains, latents = [], [], []
    for sub in raw.split(batch):
        q = torch.full(sub.shape[:2], tier, device='cuda', dtype=torch.long)
        z, g, y, _ = encode_block_batch(scene, attr, sub.flatten(0, 1), q, 0)
        zs.append(z)
        gains.append(g)
        latents.append(y)
    return torch.cat(zs), torch.cat(gains), torch.cat(latents)


def gain_wave(model, g):
    normalized = model.gain_normalizer.encode(g)
    return gain_signal(normalized, model.gain_curve, model.gain_curve.dictionary(), 0, None)


def readout(attr, z, gains, rx, tier, batch, noise, ids=None):
    xyz = rx.unit.reshape(len(z), BLOCK, 3)
    if ids is not None:
        z, gains, xyz = z[ids], gains[ids], xyz[ids]
        if noise is not None:
            noise = noise[ids]
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    pred = []
    for start in range(0, len(z), batch):
        rows = slice(start, start+batch)
        data, coord = z[rows], xyz[rows]
        if noise is not None:
            data = data+noise[rows]
        q = torch.full(data.shape[:2], tier, device=z.device, dtype=torch.long)
        y, _ = attr.receive(data, gains[rows], q, coord, 10., noise_variance=0. if noise is None else rx.power/2)
        f = attr.semantic.decode(y, q > 0, coord)
        pred.append(to_raw(f.flatten(0, 1), geom, attr).view(*q.shape, -1))
    return torch.cat(pred)


def paired_observations(args, model, scene, pairs, tier, waves):
    """同一场景、档位和试次下复用坐标、量程及增益噪声。"""
    n = len(pairs['block'])
    counts = np.full(n, BLOCK, dtype=np.int64)
    points = scene.grid[:len(scene.grid)//BLOCK*BLOCK].reshape(-1, BLOCK, 3)[pairs['block']].reshape(-1, 3)/65535.
    seed = args.seed+91
    rx = model(points, counts, scene.geom, waves[0][1], 10., seed, gain_counts=np.full(n, tier))
    obs = []
    for _, h in waves:
        frame, received, power, _, _ = model.common(scene.geom, h, 10., seed, gain_counts=np.full(n, tier))
        torch.testing.assert_close(frame, rx.frame)
        if abs(power-rx.power) > 1e-6:
            raise RuntimeError('增益噪声未配对')
        obs.append(received)
    torch.testing.assert_close(obs[0], rx.gains)
    return rx, obs


def assess(args, model, attr, scene, pairs, tier, variants, encoded, out, renderer=None):
    slot = torch.tensor(pairs['slot'], device='cuda')
    n = len(slot)
    rows = torch.arange(n, device=slot.device)
    width = THREE_RATES[tier]*2
    xs = [x[torch.arange(n), pairs['slot']].cuda() for x in variants.values()]
    waves = [(z[..., :width], g[:, :tier]) for z, g in encoded.values()]
    z, g = waves[0]
    key = f'q{tier}_'
    base = gain_wave(model, g)
    # 增量以归一化后的整块波形计距，包含其他点随邻域或共用尺度产生的变化。
    components = torch.stack([torch.stack(signal_energy(z, v, slot, base, gain_wave(model, h)), -1)
                              for v, h in waves[1:]])
    out[key+'energy'] = components.cpu().numpy()
    out[key+'oracle'] = binary_error(components.sum(-1)).cpu().numpy()
    rx, obs = paired_observations(args, model, scene, pairs, tier, waves)
    stats = space(z, slot)
    stats['rx_snr_db'] = -10*math.log10(rx.power)
    scores = []
    projections = {name: [] for name in args.render_parts}
    for draw in range(args.trials+1):
        check_memory()
        rng = torch.Generator(device='cuda').manual_seed(args.seed+1000+draw)
        noise = None if draw == 0 else attr.transmit(torch.zeros_like(z), 10., generator=rng)
        if renderer is not None:
            observed = {name: [] for name in args.render_parts}
            for f, ids in enumerate(renderer.chosen):
                both = [readout(attr, waves[i][0], obs[i], rx, tier, args.batch, noise, ids)
                        for i in (0, f+1)]
                for name in args.render_parts:
                    observed[name].append(torch.stack([renderer.project(f, r, name) for r in both], -1))
            for name in args.render_parts:
                projections[name].append(torch.stack(observed[name]))
            continue
        preds = []
        for (signal, _), gains in zip(waves, obs):
            recovered = readout(attr, signal, gains, rx, tier, args.batch, noise)
            preds.append(recovered[rows, slot])
        errors = []
        for i, name in enumerate(FIELDS, 1):
            errors.append(torch.stack([error(preds[0], xs[0], xs[i], name),
                                       error(preds[i], xs[i], xs[0], name)], -1))
        scores.append(torch.stack(errors))
    if renderer is not None:
        for name, values in projections.items():
            suffix = 'projection' if name == 'block' else 'projection_'+name
            out[key+suffix] = torch.stack(values).cpu().numpy()
    else:
        out[key+'errors'] = torch.stack(scores).cpu().numpy()
    return stats


def inspect(args, model, attr, scene, tier, folder):
    pairs = read(args.pairs/(scene.name+'.json'))
    if (pairs['fingerprint'] != scene.record['fingerprint'] or pairs['fields'] != list(FIELDS)
            or pairs['scene'] != scene.name):
        raise ValueError('渲染样本与场景不一致')
    variants = dict(paired_blocks(scene, pairs))
    attr.set_scene_geometry(scene.geom)
    encoded, out, report = {}, {}, {}
    out['mse'] = np.array([pairs['source_mse'][v] for v in pairs['views']]).mean(0)
    renderer = RenderPairs(scene, pairs, args.render_samples) if args.render_samples else None
    if renderer is not None:
        out['chosen'] = renderer.chosen
    for name, raw in variants.items():
        check_memory()
        z, g, y = send(attr, scene, raw, tier, args.batch)
        if name == 'original':
            original = y
        else:
            out[name+'_latent_sq'] = (y-original).square().sum((1, 2)).cpu().numpy()
        encoded[name] = z, g
    for level in range(1, tier+1):
        if level < tier:
            # 对均匀布局重新编码，确保使用原有前缀的距离分解成立。
            first = variants['original'][:args.batch]
            a, b, _ = send(attr, scene, first, level, args.batch)
            z, g = encoded['original']
            torch.testing.assert_close(a, z[:len(a), :, :a.size(-1)], rtol=0., atol=0.)
            torch.testing.assert_close(b, g[:len(a), :level], rtol=0., atol=0.)
        report[level] = assess(args, model, attr, scene, pairs, level, variants, encoded, out, renderer)
        attr.set_scene_geometry(scene.geom)
        print(folder.name, scene.name, level, 'median distances',
              np.sqrt(np.median(out[f'q{level}_energy'].sum(-1), axis=1)).round(3),
              'peak MiB', round(torch.cuda.max_memory_reserved()/2**20), flush=True)
    if any(not np.isfinite(v).all() for v in out.values()):
        raise RuntimeError('检测到非有限值')
    np.savez_compressed(folder/(scene.name+'.npz'), **out)
    write(folder/(scene.name+'.json'), report)


def trained_tier(saved):
    p, step = saved['plan'], saved['progress']['step']
    if (saved['family'] != THREE_FAMILY or p['settings']['snr'] != 10.
            or not p['channel']['attribute_context'] or not p['channel']['wire_repair']):
        raise ValueError('需要 10 dB 三档属性信道和码字修复检查点')
    for phase in p['schedule']:
        if 0 < step <= phase['steps'] and phase['phase'] == 'render':
            return phase['stage'], step
        step -= phase['steps']
    raise ValueError('只接受正在渲染精修或已完成精修的档位')


@torch.no_grad()
def run(args):
    if args.device != 'cuda' or args.batch < 1 or args.trials < 1:
        raise ValueError('需要 CUDA、正批量和噪声试次')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.phase = 'check'
    args.out.mkdir(parents=True, exist_ok=False)
    model, _, _, _, _, geom = codec(args, SCENES[:2])
    write(args.out/'plan.json', dict(geometry=geom, seed=args.seed, trials=args.trials, fields=list(FIELDS),
          pair_hashes={s: digest(args.pairs/(s+'.json')) for s in args.scenes},
          energy=['own', 'other_in_block', 'gain_three_copies'],
          render_samples=args.render_samples, render_parts=args.render_parts, batch=args.batch, snr_db=10.,
          scores='[clean then AWGN trials, field, block, original vs changed]',
          metric=('render projection onto the source image change, original=0, changed=1'
                  if args.render_samples else 'nearest raw attribute error, half credit for ties')))
    start = time.monotonic()
    for label, path in args.endpoint:
        if Path(label).name != label or label in ('', '.', '..'):
            raise ValueError('检查点名称无效')
        folder = args.out/label
        folder.mkdir()
        path = Path(path)
        saved = load(path)
        tier, step = trained_tier(saved)
        attr = restore_attribute_state(saved, {}, args.device)
        write(folder/'plan.json', dict(checkpoint=str(path), sha256=digest(path),
              tier=tier, render_step=step, global_step=saved['progress']['step'], channel=saved['plan']['channel']))
        for scene in scene_data(args, saved['plan']):
            inspect(args, model, attr, scene, tier, folder)
            print('elapsed seconds', round(time.monotonic()-start), flush=True)
        del attr, saved
    print('complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'pairs'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--endpoint', nargs=2, action='append', required=True, metavar=('NAME', 'FILE'))
    parser.add_argument('--scenes', nargs='+', default=['truck', 'playroom', 'bonsai'])
    parser.add_argument('--memory-fraction', type=float, default=.10)
    parser.add_argument('--trials', type=int, default=8)
    parser.add_argument('--render-samples', type=int, default=0, help='各属性复核的块数，0 表示评估全部属性判别')
    parser.add_argument('--render-parts', nargs='+', choices=('block', 'point', 'field'), default=['block'])
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--seed', type=int, default=20261222)
    run(parser.parse_args())
