"""交换同一发送信号的两个独立噪声样本在指定方向上的分量，测量渲染波动。"""
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .codeword_pairs import FIELDS, RenderPairs, check_memory, paired_blocks, scene_data
from .codeword_separation import THREE_RATES, paired_observations, readout, send, trained_tier
from .context_curve_experiment import SCENES
from .displacement_evaluation import restore_attribute_state
from .displacement_experiment import base_args
from .online_geometry_training import digest, load, read, write
from .value_experiment import codec


def unit(x):
    norm = x.flatten(1).norm(dim=1)
    if not (norm > 0).all():
        raise ValueError('没有可交换的属性波形方向')
    return x/norm[:, None, None]


def matched(direction, generator, prefix=16):
    """随机对照在每个点、每个增量上的能量与指定单位方向相同。"""
    z = torch.randn(direction.shape, device=direction.device, dtype=direction.dtype, generator=generator)
    rows = []
    for x, y in zip(direction.split([prefix, direction.size(-1)-prefix], -1),
                    z.split([prefix, z.size(-1)-prefix], -1)):
        rows.append(torch.nn.functional.normalize(y, dim=-1)*x.norm(dim=-1, keepdim=True))
    return torch.cat(rows, -1)


def exchange(a, b, u):
    delta = (u*(b-a)).sum((1, 2), keepdim=True)*u
    return a+delta, b-delta


def axes(d, prefix):
    result = dict(joint=unit(d))
    if d.shape[-1] > prefix:
        base = d.clone()
        base[..., prefix:] = 0
        result.update(prefix=unit(base), increment=unit(d-base))
    return result


def compare(images, pixels, direction):
    """对称交换。每对测量保留全图平方差和沿源图差异的投影能量，均为半平方差。"""
    a, b = images[:2]

    def energy(x):
        return torch.stack((torch.dot(x, x), torch.dot(x[pixels], direction).square()))*.5

    result = [energy(a-b)]
    for left, right in zip(images[2::2], images[3::2], strict=True):
        result.extend([.5*(energy(a-left)+energy(b-right)), .5*(energy(a-right)+energy(b-left))])
    return torch.stack(result)


def paint(renderer, raw):
    rows = []
    for i, (name, sl, pixels, _, contrast) in enumerate(p for group in renderer.probes for p in group):
        saved = renderer.raw[sl].clone()
        images = []
        try:
            for variant in raw:
                renderer.raw[sl] = variant[i]
                images.append(renderer.image(name))
            rows.append(compare(images, pixels, contrast/contrast.norm()))
        finally:
            renderer.raw[sl] = saved
    return torch.stack(rows).cpu().numpy()


def inspect(args, scene, model, attr, tiers, count):
    pairs = read(args.pairs/(scene.name+'.json'))
    if pairs['fingerprint'] != scene.record['fingerprint'] or pairs['fields'] != list(FIELDS):
        raise ValueError('点云或属性顺序已变化')
    renderer = RenderPairs(scene, pairs, count)
    with np.load(args.reference/(scene.name+'.npz')) as archive:
        np.testing.assert_array_equal(renderer.chosen, archive['chosen'])
    ids = torch.tensor(renderer.chosen, device='cuda')
    flat = ids.flatten()
    attr.set_scene_geometry(scene.geom)
    raw = iter(paired_blocks(scene, pairs))
    z, g, _ = send(attr, scene, next(raw)[1], tiers, args.batch)
    d = torch.cat([send(attr, scene, block[ix.cpu()], tiers, args.batch)[0]-z[ix]
                   for ix, (_, block) in zip(ids, raw, strict=True)])
    prefix = 2*THREE_RATES[1]
    for tier in range(1, tiers+1):
        width = 2*THREE_RATES[tier]
        wave = z[..., :width]
        rx, obs = paired_observations(args, model, scene, pairs, tier, [(wave, g[:, :tier])])
        signal, gain = wave[flat], obs[0][flat]
        # 同一批已收到的坐标及增益随取样索引重复使用。
        fixed = SimpleNamespace(frame=rx.frame, power=rx.power, unit=rx.unit.reshape(*wave.shape[:2], 3)[flat])
        direction = axes(d[..., :width], prefix)
        start = time.monotonic()
        results = []
        for trial in range(args.trials):
            check_memory()
            rng = torch.Generator(device='cuda').manual_seed(args.seed+10001+trial)
            a, b = (attr.transmit(torch.zeros_like(wave), 10., generator=rng)[flat] for _ in range(2))
            samples = [a, b]
            labels = ['all']
            for name, u in direction.items():
                for label, row in ((name, u), (name+'_random', matched(u, rng, prefix))):
                    samples.extend(exchange(a, b, row))
                    labels.extend([label, label+'_complement'])
            restored = [readout(attr, signal, gain, fixed, tier, args.batch, noise) for noise in samples]
            results.append(paint(renderer, restored))
            if not np.isfinite(results[-1]).all():
                raise RuntimeError('非有限值')
            print(scene.name, tier, trial+1, round(time.monotonic()-start, 1),
                  'sec, MiB', torch.cuda.max_memory_reserved()//2**20, flush=True)
        values = np.stack(results)
        summary = values.sum((0, 1))
        print(scene.name, tier, 'projection ratios', dict(zip(labels, (summary[:, 1]/summary[0, 1]).round(4))))
        np.savez_compressed(args.out/f'{scene.name}_q{tier}.npz', values=values, labels=labels,
            blocks=np.array(pairs['block'])[renderer.chosen].flatten(), fields=np.repeat(list(FIELDS), count),
            samples=renderer.chosen.flatten(), distance=d[..., :width].flatten(1).norm(dim=-1).cpu().numpy())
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
          pair_hashes=ref['pair_hashes'], count=ref['render_samples'],
          metrics='[paired draw, sample, variant, image or projected half squared L2], source A sent',
          control='point and layer norm matched, independent random orientation each trial',
          fixed='received JSCC coordinates, range and block gain, estimated receiver noise variance'))
    for scene in scene_data(args, saved['plan']):
        inspect(args, scene, model, attr, tiers, ref['render_samples'])
    print('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'pairs', 'reference', 'endpoint'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--memory-fraction', type=float, default=.2)
    run(parser.parse_args())
