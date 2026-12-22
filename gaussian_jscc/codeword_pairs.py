"""同一空间块内只换一个高斯的一组属性，用完整源场景渲染测量差异。"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .allocation import scene_fingerprint
from .online_geometry_scene import BLOCK, sources
from .online_geometry_training import digest, read, render, write


FIELDS = dict(opacity=slice(3, 4), scale=slice(4, 7), rotation=slice(7, 11),
              dc=slice(11, 14), sh=slice(14, None))


def check_memory():
    free, _ = torch.cuda.mem_get_info()
    if free < 768 * 1024**2:
        raise RuntimeError('共享卡剩余显存低于 768 MiB，停止检查')


def scene_data(args, plan):
    entries = {s['name']: s for s in read(args.manifest)['scenes']}
    records = {name: dict(plan['scene_records'][name], ply_sha256=digest(args.root/entries[name]['ply']))
               for name in args.scenes}
    for scene in sources(args.manifest, args.root, records):
        if scene_fingerprint(scene.raw[np.argsort(scene.order)]) != scene.record['fingerprint']:
            raise ValueError(f'{scene.name} 点云指纹不一致')
        yield scene


def choose(raw, cameras, count, seed):
    """从有点投影落在画面内的完整块中均匀选块，每块均匀选一个画内点。"""
    rng = np.random.default_rng(seed)
    xyz = raw[:len(raw)//BLOCK*BLOCK, :3]
    keep = torch.zeros(len(xyz), dtype=torch.bool)
    for camera in cameras:
        matrix = camera.full_proj_transform.cpu()
        clip = xyz @ matrix[:3] + matrix[3]
        keep |= (clip[:, 3] > .2) & (clip[:, :2].abs().amax(1) < clip[:, 3])
    mask = keep.view(-1, BLOCK).numpy()
    blocks = np.sort(rng.choice(np.flatnonzero(mask.any(1)), size=count, replace=False))
    slot = np.asarray([rng.choice(np.flatnonzero(mask[i])) for i in blocks])
    xyz = xyz.view(-1, BLOCK, 3)[blocks]
    distance = (xyz - xyz[np.arange(count), slot, None]).square().sum(-1)
    distance[np.arange(count), slot] = torch.inf
    near = distance.argsort(dim=1, stable=True)[:, :16].numpy()
    donor = near[np.arange(count), rng.integers(16, size=count)]
    return blocks, slot, donor


def paired_blocks(scene, pairs):
    ids = torch.tensor(pairs['block'])
    slot, donor = (torch.tensor(pairs[k]) for k in ('slot', 'donor'))
    rows = torch.arange(len(ids))
    base = scene.raw[:len(scene.raw)//BLOCK*BLOCK].view(-1, BLOCK, scene.raw.shape[-1])[ids]
    other = base[rows, donor]
    yield 'original', base
    for name, sl in FIELDS.items():
        changed = base.clone()
        changed[rows, slot, sl] = other[:, sl]
        yield name, changed


def select_views(mse, n):
    """按每场景、每属性的源图影响排序，从最高四分位等间隔取样。"""
    mean = mse.mean(0)
    if not 1 <= n <= mean.shape[1]//4:
        raise ValueError('渲染复核数量超过最高四分位')
    ranks = np.linspace(0, mean.shape[1]//4, n, endpoint=False, dtype=int)
    chosen = np.argsort(-mean, axis=1, kind='stable')[:, ranks]
    fields = np.arange(len(mean))[:, None]
    if (mean[fields, chosen] <= 0).any():
        raise ValueError('样本没有可见渲染差异')
    return chosen, mse.argmax(0)[fields, chosen]


class RenderPairs:
    """把恢复的单属性、单点或整块放回源场景，用两候选图的差向量测量恢复结果。"""
    def __init__(self, scene, pairs, n):
        names = pairs['views']
        self.cams, ref = scene.views(selected=names)
        self.degree, self.white = scene.degree, ref.white_background
        self.raw = scene.raw.cuda()
        mse = np.array([pairs['source_mse'][v] for v in names])
        self.chosen, views = select_views(mse, n)
        self.slots = np.asarray(pairs['slot'])[self.chosen]
        self.probes = []
        refs = {name: self.image(name) for name in names}
        for f, sl in enumerate(FIELDS.values()):
            group = []
            for idx, view in zip(self.chosen[f], views[f]):
                block = pairs['block'][idx]*BLOCK
                point, donor = block+pairs['slot'][idx], block+pairs['donor'][idx]
                src = self.raw[point, sl].clone()
                self.raw[point, sl] = self.raw[donor, sl]
                name = names[view]
                diff = self.image(name)-refs[name]
                self.raw[point, sl] = src
                if not np.isclose(float(diff.square().mean()), mse[view, f, idx], rtol=2e-4, atol=1e-18):
                    raise ValueError('单点重渲染与选样时源图差异不一致')
                pixels = diff.nonzero().flatten()
                delta = diff[pixels]
                group.append((name, slice(block, block+BLOCK), pixels, refs[name][pixels],
                              delta/delta.square().sum()))
            self.probes.append(group)

    def image(self, name):
        return render(self.raw, self.cams[name], self.degree, self.white).flatten()

    def project(self, f, blocks, part='block'):
        # A 的投影为 0，B 的投影为 1，0.5 是两张源图在像素 MSE 下的等距分界。
        scores = []
        for i, (replacement, probe) in enumerate(zip(blocks, self.probes[f], strict=True)):
            name, sl, pixels, reference, direction = probe
            if part == 'block':
                key = sl
            elif part in ('point', 'field'):
                slot = int(self.slots[f, i])
                cols = list(FIELDS.values())[f] if part == 'field' else slice(None)
                key = (sl.start+slot, cols)
                replacement = replacement[slot, cols]
            else:
                raise ValueError('未知的渲染复核范围')
            original = self.raw[key].clone()
            self.raw[key] = replacement
            scores.append(torch.dot(self.image(name)[pixels]-reference, direction))
            self.raw[key] = original
        return torch.stack(scores)


@torch.no_grad()
def measure(scene, args):
    names = scene.record['validation_view_names']
    if not 0 < args.views <= len(names):
        raise ValueError('验证视角数无效')
    names = [names[i] for i in np.linspace(0, len(names), args.views, endpoint=False, dtype=int)]
    cams, ref = scene.views(selected=names)
    blocks, slot, donor = choose(scene.raw, cams.values(), args.blocks, args.seed)
    result = dict(scene=scene.name, views=names, seed=args.seed, fingerprint=scene.record['fingerprint'],
                  block=blocks.tolist(), slot=slot.tolist(), donor=donor.tolist(), source_mse={})
    raw = scene.raw.cuda()
    original = raw[blocks*BLOCK+slot]
    replacements = raw[blocks*BLOCK+donor]
    for name in names:
        check_memory()
        def image():
            return render(raw, cams[name], scene.degree, ref.white_background)
        base = image()
        errors = torch.empty(len(FIELDS), args.blocks, device=raw.device)
        for i, index in enumerate((blocks*BLOCK+slot).tolist()):
            if i % 32 == 0:
                check_memory()
            for f, sl in enumerate(FIELDS.values()):
                raw[index, sl] = replacements[i, sl]
                errors[f, i] = (image()-base).square().mean()
                raw[index, sl] = original[i, sl]
        if not torch.equal(raw[blocks*BLOCK+slot], original) or not torch.isfinite(errors).all():
            raise RuntimeError('源场景还原或渲染检查失败')
        result['source_mse'][name] = errors.tolist()
        print(scene.name, name, 'positive', (errors > 0).sum(1).tolist(),
              'peak MiB', round(torch.cuda.max_memory_reserved()/2**20), flush=True)
    result['fields'] = list(FIELDS)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'manifest', 'plan', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--scenes', nargs='+', default=['truck', 'playroom', 'bonsai'])
    parser.add_argument('--blocks', type=int, default=256)
    parser.add_argument('--views', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261222)
    parser.add_argument('--memory-fraction', type=float, default=.10)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=False)
    for scene in scene_data(args, read(args.plan)):
        write(args.out/(scene.name+'.json'), measure(scene, args))


if __name__ == '__main__':
    main()
