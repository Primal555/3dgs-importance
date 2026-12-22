"""对同一高斯的两个替代状态直接比较发送方向、源图方向和整块接收后的渲染误差。"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .codeword_pairs import FIELDS, check_memory, paired_blocks, scene_data
from .codeword_separation import (binary_error, gain_wave, paired_observations, readout,
                                  send, trained_tier, THREE_RATES)
from .context_curve_experiment import SCENES
from .displacement_evaluation import restore_attribute_state
from .displacement_experiment import base_args
from .online_geometry_scene import BLOCK
from .online_geometry_training import digest, load, read, render, write
from .value_experiment import codec


def candidates(mse):
    """每个属性在一个场景内独立取最高四分位，保留作用在同一个点上的所有组合。"""
    top = np.zeros(mse.shape, dtype=bool)
    ids = np.argsort(-mse, axis=1, kind='stable')[:, :mse.shape[1]//4]
    np.put_along_axis(top, ids, True, axis=1)
    return np.asarray([(i, a, b) for i, mask in enumerate((top & (mse > 0)).T)
                       for a, b in combinations(np.flatnonzero(mask), 2)], dtype=int).reshape(-1, 3)


def pair_geometry(x, y):
    """末维为展平的波形或图像。保留余弦正负号，距离从差向量直接计算。"""
    a, b = torch.linalg.vector_norm(x, dim=-1), torch.linalg.vector_norm(y, dim=-1)
    cos = ((x*y).sum(-1)/(a*b).clamp_min(1.e-30)).clamp(-1., 1.)
    return torch.stack((a, b, cos, (x-y).square().sum(-1)), -1)


def wave_geometry(waves, gains, ids, slot, chunk=32):
    """差向量涵盖实际发送的整块属性和三次增益观测，另存本点的方向。"""
    z = torch.stack([x[0] for x in waves])
    g = torch.stack(gains).flatten(2)
    result = []
    for group in ids.split(chunk):
        i, a, b = group.unbind(-1)
        def delta(f):
            v = z[f+1, i]-z[0, i]
            h = g[f+1, i]-g[0, i]
            full = torch.cat((v.flatten(1), h.repeat(1, 3)), -1)
            own = v[torch.arange(len(i), device=i.device), slot[i]]
            return full, own
        result.append(torch.stack([pair_geometry(x, y) for x, y in zip(delta(a), delta(b))], 1))
    return torch.cat(result)


def score_image(observed, pixels, left, delta, side):
    """observed 为恢复图相对未改动源图的差，投影以左候选为 0、右候选为 1。"""
    local = observed[pixels]-left
    score = torch.dot(local, delta)/delta.square().sum()
    observed[pixels] = local-side*delta
    return torch.stack((score, observed.square().mean()))


class Views:
    def __init__(self, scene, pairs, ids):
        self.raw = scene.raw.cuda()
        names = pairs['views']
        cameras, ref = scene.views(selected=names)
        self.cams = [cameras[name] for name in names]
        self.degree, self.white = scene.degree, ref.white_background
        self.refs = [self.image(i) for i in range(len(names))]
        self.probes = []
        self.ids = ids
        slices = list(FIELDS.values())
        geometry = []
        blocks, slots, donors = (np.asarray(pairs[k]) for k in ('block', 'slot', 'donor'))
        self.blocks = blocks
        # 每个点的每项变化只渲染一次每个视角。保存最能辨识两个替代状态的视角。
        for i in np.unique(ids[:, 0]):
            check_memory()
            start = blocks[i]*BLOCK
            slot = start+slots[i]
            rows = ids[ids[:, 0] == i]
            changes = {}
            for f in np.unique(rows[:, 1:]):
                col = slices[f]
                saved = self.raw[slot, col].clone()
                try:
                    self.raw[slot, col] = self.raw[start+donors[i], col]
                    changes[f] = torch.stack([self.image(v)-base for v, base in enumerate(self.refs)])
                finally:
                    self.raw[slot, col] = saved
            for _, a, b in rows:
                x, y = changes[a], changes[b]
                geo = pair_geometry(x.flatten(), y.flatten())
                v = int((x-y).square().sum(-1).argmax())
                delta = y[v]-x[v]
                pixels = ((x[v] != 0) | (y[v] != 0)).nonzero().flatten()
                if not pixels.numel() or not (delta.square().sum() > 0):
                    raise ValueError('两个替代状态的源图完全相同')
                self.probes.append((v, pixels, x[v, pixels], delta[pixels]))
                geometry.append(geo)
        self.geometry = torch.stack(geometry).cpu().numpy()
        self.size = self.refs[0].numel()

    def image(self, v):
        return render(self.raw, self.cams[v], self.degree, self.white).flatten()

    def evaluate(self, recovered):
        result = []
        for (i, a, b), (v, pixels, left, delta) in zip(self.ids, self.probes, strict=True):
            sl = slice(self.blocks[i]*BLOCK, (self.blocks[i]+1)*BLOCK)
            before = self.raw[sl].clone()
            current = []
            try:
                for side, field in enumerate((a, b)):
                    self.raw[sl] = recovered[field][i]
                    obs = self.image(v)-self.refs[v]
                    current.append(score_image(obs, pixels, left, delta, side))
            finally:
                self.raw[sl] = before
            result.append(torch.stack(current))
        return torch.stack(result).cpu().numpy()


def replay(args, scene, attr, model, pairs, tier, waves, views):
    rx, obs = paired_observations(args, model, scene, pairs, tier, waves)
    result = []
    for draw in range(args.trials+1):
        check_memory()
        rng = torch.Generator(device='cuda').manual_seed(args.seed+1000+draw)
        noise = None if draw == 0 else attr.transmit(torch.zeros_like(waves[0][0]), 10., generator=rng)
        recovered = [readout(attr, wave, obs[i], rx, tier, args.batch, noise)
                     for i, (wave, _) in enumerate(waves[1:], 1)]
        result.append(views.evaluate(recovered))
        if draw in (0, args.trials):
            print(scene.name, 'q', tier, 'draw', draw, 'reserved MiB', torch.cuda.max_memory_reserved()//2**20)
    return np.stack(result)


def inspect(args, model, attr, scene, tiers):
    pairs = read(args.pairs/(scene.name+'.json'))
    if pairs['fingerprint'] != scene.record['fingerprint'] or pairs['fields'] != list(FIELDS):
        raise ValueError('点云或属性顺序已变化')
    with np.load(args.reference/(scene.name+'.npz')) as archive:
        ref = dict(archive)
    ids = candidates(ref['mse'])
    if len(ids) == 0:
        raise ValueError('没有同一高斯的可见变化组合')
    print(scene.name, len(ids), 'combinations on', len(np.unique(ids[:, 0])), 'Gaussians')
    index = torch.as_tensor(ids, device='cuda')
    slots = torch.tensor(pairs['slot'], device='cuda')
    attr.set_scene_geometry(scene.geom)
    encoded = [send(attr, scene, raw, tiers, args.batch)[:2] for _, raw in paired_blocks(scene, pairs)]
    geometry = {}
    i, a, b = ids.T
    for tier in range(1, tiers+1):
        waves = [(z[..., :2*THREE_RATES[tier]], g[:, :tier]) for z, g in encoded]
        values = wave_geometry(waves, [gain_wave(model, g) for _, g in waves], index, slots)
        shape = values.cpu().numpy()
        energy = ref[f'q{tier}_energy']
        target = np.stack([energy[a, i], energy[b, i]], axis=1)
        np.testing.assert_allclose(shape[:, 0, :2]**2, target.sum(-1), rtol=.002, atol=2.e-5)
        np.testing.assert_allclose(shape[:, 1, :2]**2, target[:, :, 0], rtol=.002, atol=2.e-5)
        geometry[f'q{tier}'] = shape
        geometry[f'q{tier}_oracle'] = binary_error(values[:, 0, 3]).cpu().numpy()
        print(scene.name, tier, 'cos quantiles', np.quantile(shape[:, 0, 2], [.1, .5, .9, .99]))
    np.savez_compressed(args.out/(scene.name+'_waves.npz'), ids=ids, **geometry)

    views = Views(scene, pairs, ids)
    target = np.stack([ref['mse'][a, i], ref['mse'][b, i]], axis=1)
    np.testing.assert_allclose(views.geometry[:, :2]**2/(len(pairs['views'])*views.size),
                               target, rtol=.002, atol=1.e-17)
    info = dict(ids=ids, blocks=np.asarray(pairs['block'])[i], image=views.geometry,
                pixels=views.size, view=np.array([p[0] for p in views.probes]))
    for tier in range(1, tiers+1):
        waves = [(z[..., :2*THREE_RATES[tier]], g[:, :tier]) for z, g in encoded]
        result = replay(args, scene, attr, model, pairs, tier, waves, views)
        if not np.isfinite(result).all():
            raise ValueError('出现非有限渲染值')
        np.savez_compressed(args.out/f'{scene.name}_q{tier}.npz', **info,
                            wave=geometry[f'q{tier}'], oracle=geometry[f'q{tier}_oracle'],
                            projection=result[..., 0], source_mse=result[..., 1])
        attr.set_scene_geometry(scene.geom)


@torch.no_grad()
def run(args):
    if args.device != 'cuda' or not 0 < args.memory_fraction <= 1:
        raise ValueError('需要 CUDA 和有效显存配额')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = read(args.reference.parent/'plan.json')
    target = read(args.reference/'plan.json')
    args.scenes = list(ref['pair_hashes'])
    args.seed, args.trials, args.batch = (ref[k] for k in ('seed', 'trials', 'batch'))
    if (args.trials < 2 or ref['snr_db'] != 10 or ref['fields'] != list(FIELDS)
            or target['sha256'] != digest(args.endpoint)
            or any(digest(args.pairs/(s+'.json')) != h for s, h in ref['pair_hashes'].items())):
        raise ValueError('检查点、噪声或配对数据不一致')
    args.phase = 'check'
    model, _, _, _, _, geom = codec(args, SCENES[:2])
    if geom != ref['geometry']:
        raise ValueError('坐标和增益链路不一致')
    saved = load(args.endpoint)
    tiers, step = trained_tier(saved)
    attr = restore_attribute_state(saved, {}, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/'plan.json', dict(geometry=geom, endpoint_sha256=target['sha256'], tier=tiers,
          render_step=step, fields=list(FIELDS), seed=args.seed, trials=args.trials, batch=args.batch,
          pair_hashes=ref['pair_hashes'], ids=['sample_index', 'left_field', 'right_field'],
          wave=['block_with_gains', 'own_only'], columns=['left_norm', 'right_norm', 'cos', 'distance_sq'],
          image='concatenated source RGB changes across all probe views',
          metrics='[attribute clean then AWGN, pair, side], maximum source contrast view, restored block'))
    for scene in scene_data(args, saved['plan']):
        inspect(args, model, attr, scene, tiers)
    print('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'pairs', 'reference', 'endpoint'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--memory-fraction', type=float, default=.2)
    run(parser.parse_args())
