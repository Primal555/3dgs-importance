"""接收端可辨识性检查。用另外两场景的观测矩拟合线性投影，冻结所有编解码器。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import torch

from .coordinated_direction import FIXED
from .independent_direction import LOCAL, pad_blocks
from .jacobian_axis import known_map
from .jacobian_axis_probe import fingerprint
from .low_energy_axes import VERSION, archive
from .mean_direction_model import grouped
from .online_geometry_training import digest, read, write
from .progressive_attribute_channel import LayeredAttributeCodec
from .progressive_power import TRAIN, STAGES, section
from .progressive_power_cache import frozen_prefix
from .value_experiment import save


RIDGE = .05
WORKERS = 8


def upper(matrix):
    a, b = torch.triu_indices(matrix.size(-1), matrix.size(-1), device=matrix.device)
    return matrix[..., a, b]


def observations(wave, live):
    """可观测特征只使用本次收包的组均值和组内协方差。"""
    b, _, w = wave.shape
    valid = live.unflatten(1, (-1, LOCAL)).unsqueeze(-1)
    x = wave.reshape(b, -1, LOCAL, w).masked_fill(~valid, 0.)
    count = valid.sum(-2)
    mean = x.sum(-2)/count.clamp_min(1)
    d = (x-mean.unsqueeze(-2)).masked_fill(~valid, 0.)
    cov = (d.mT @ d)/(count-1).clamp_min(1).unsqueeze(-1)
    return torch.cat((mean, upper(cov)), -1), count.squeeze(-1) > 1


def columns(full, sl, device):
    """宽收包上取子矩阵，列顺序与只收到指定段时相同。"""
    rows = torch.arange(full, device=device)
    keep = (rows >= sl.start) & (rows < sl.stop)
    a, b = torch.triu_indices(full, full, device=device)
    index = torch.cat((keep, keep[a] & keep[b]))
    return index.nonzero().flatten()


def moments(features, targets):
    x = torch.cat((features, torch.ones_like(features[:, :1])), 1)
    # 乘法在 GPU 上整批完成，只对归一后的统计量和线性方程组使用双精度。
    return (x.T @ x).double()/len(x), (x.T @ targets).double()/len(x)


def regression(xx, xy, ids):
    """标准化后的闭式岭回归。截距免惩罚，两种观测条件用相同的正则强度。"""
    x = xx[ids, -1]
    y = xy[-1]
    cov = xx[ids][:, ids]-torch.outer(x, x)
    xy = xy[ids]-torch.outer(x, y)
    scale = cov.diag().clamp_min(1.e-8)
    cov.diagonal().add_(RIDGE*scale+1.e-10)
    w = torch.linalg.solve(cov, xy)
    if not torch.isfinite(w).all():
        raise ValueError('接收估计器校准异常')
    return w.float(), (y-x @ w).float()


def scene_moments(job, scene, device, profiles):
    src = job/'source'
    folder = job/'split'/scene
    record = read(folder/'complete.json')
    report = read(src/'fit'/scene/'complete.json')
    plan = report['plans']['3']
    raw = archive(src/'probe'/scene/'q3'/'clean.pt')
    frames = archive(src/'fit'/scene/'frames.pt')
    parts = archive(folder/'bands.pt')
    if (record['version'] != VERSION or record['frames'] != report['sha256']
            or digest(folder/'bands.pt') != record['sha256']
            or digest(src/'fit'/scene/'frames.pt') != record['frames']
            or set(plan['training_draws']) & set(plan['draws'])):
        raise ValueError('方向或校准样本不匹配')
    bank, ids = frozen_prefix(src/'partial', plan['base'], 3, device, coordinated=True, partial=True)
    # 整档无删点，源槽顺序与收包顺序相同。逐项验证再按原始生成批量抽噪声。
    counts = raw['counts']
    z = raw['code'].to(device)
    if (ids != plan['prefix'] or plan['layout'] != 'uniform'
            or fingerprint(torch.arange(len(z))) != plan['ids']
            or any(fingerprint(z[:, section(k)]) != plan['hashes'][k-1] for k in STAGES)):
        raise ValueError('高斯行序或保护参数不同')
    clean, live = pad_blocks(z, counts)
    sent = torch.empty_like(clean)
    target = []
    for k, layer in enumerate(bank, 1):
        axes = parts[k]['energy'].to(device)
        ratio = frames[k]['ratio'].to(device)
        sent[..., section(k)] = known_map(clean[..., section(k)], live, layer.basis[:, :layer.rank],
                                         axes, ratio)[0]
        target.append(upper(axes @ axes.mT))
        if k not in profiles:
            profiles[k] = profile_projection(target[-1], axes.size(-2))
    target = torch.cat(target, -1)
    xx = xy = None
    for seed in plan['training_draws']:
        rng = torch.Generator(device=device).manual_seed(seed+56)
        eps = LayeredAttributeCodec.transmit(torch.zeros_like(clean), plan['snr_db'], generator=rng,
                                             chunks=plan['batch'])
        obs = sent+((clean+eps)-clean)
        x, valid = observations(obs, live)
        a, b = moments(x[valid], target[valid])
        xx, xy = (a, b) if xx is None else (xx+a, xy+b)
        del x, obs, eps
    n = len(plan['training_draws'])
    return xx/n, xy/n, dict(draws=plan['training_draws'], groups=int(valid.sum()), bands=record['sha256'])


def sources_for(scene):
    if scene not in TRAIN:
        raise ValueError('未登记的场景')
    return [s for s in TRAIN if s != scene]


def input_slice(k, mode):
    sl = section(k)
    if mode == 'current':
        return sl
    if mode == 'prefix':
        return slice(0, sl.stop)
    raise ValueError('未知接收输入')


@torch.no_grad()
def calibrate(job, device):
    start = time.monotonic()
    torch.set_num_threads(1)
    stats, profiles = {}, {}
    for scene in TRAIN:
        torch.cuda.reset_peak_memory_stats(device)
        stats[scene] = scene_moments(job, scene, device, profiles)
        print(scene, 'moments', stats[scene][2], 'peak MiB',
              torch.cuda.max_memory_allocated(device)//2**20, round(time.monotonic()-start, 1), flush=True)
    for scene in TRAIN:
        chosen = sources_for(scene)
        xx, xy = (sum(stats[s][i] for s in chosen)/len(chosen) for i in range(2))
        offset, result = 0, {}
        for k in STAGES:
            w = section(k).stop-section(k).start
            end = offset+w*(w+1)//2
            # 无本地观测时，平均投影的前 r 维最大化校准集的平均重叠。只用来评分。
            result[k, 'prior'] = (leading_frame(xy[-1, offset:end].float(), w).cpu(),)
            for mode in ('current', 'prefix') if k > 1 else ('current',):
                ids = columns(96, input_slice(k, mode), device)
                weights = regression(xx, xy[:, offset:end], ids)
                result[k, mode] = tuple(t.cpu() for t in weights)
            offset = end
        folder = job/'calibration'/scene
        folder.mkdir(exist_ok=True, parents=True)
        save(folder/'weights.pt', result)
        write(folder/'complete.json', dict(version=VERSION, excluded=scene, ridge=RIDGE,
              sources={s: stats[s][2] for s in chosen}, sha256=digest(folder/'weights.pt'), profiles=profiles,
              elapsed=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated(device)//2**20))
        print(scene, 'excluded', chosen, round(time.monotonic()-start, 1), flush=True)


def leading_frame(prediction, width, pool=None):
    """取预测对称矩阵的最近定秩正交投影，特征向量翻转不影响结果。"""
    shape = prediction.shape[:-1]
    flat = prediction.reshape(-1, prediction.size(-1)).cpu()
    a, b = torch.triu_indices(width, width)

    def solve(part):
        matrix = part.new_zeros(len(part), width, width)
        matrix[:, a, b] = part
        # 只读取上三角。
        return torch.linalg.eigh(matrix, UPLO='U').eigenvectors[..., -width//4:].contiguous()

    if pool is None:
        frames = solve(flat)
    else:
        frames = torch.cat(list(pool.map(solve, flat.split(512))))
    return frames.reshape(*shape, width, width//4).to(prediction.device)


def profile_projection(projector, width):
    """对同批真实投影比较 CPU 整批求解与多线程分片。比较投影以消除基的旋转歧义。"""
    data = projector.cpu()
    start = time.monotonic()
    single = leading_frame(data, width)
    full = time.monotonic()-start
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        start = time.monotonic()
        multi = leading_frame(data, width, pool)
        divided = time.monotonic()-start
    torch.testing.assert_close(single @ single.mT, multi @ multi.mT, atol=2.e-5, rtol=2.e-4)
    profile = dict(groups=data.size(0)*data.size(1), full=full, divided=divided,
                   chunk=512 if divided < .99*full else 0)
    print('projection', width, profile, flush=True)
    return profile


class Independent:
    """收包路径不读取发端的方向、倍率、标记、场景标签或雅可比。标签仅用于离线评分。"""
    def __init__(self, job, scene, layers, counts, device):
        folder = job/'calibration'/scene
        meta = read(folder/'complete.json')
        if (meta['excluded'] != scene or set(meta['sources']) != set(sources_for(scene))
                or meta['version'] != VERSION or digest(folder/'weights.pt') != meta['sha256']):
            raise ValueError('读出器跨场景排除条件不满足')
        self.metadata = meta
        self.layers, self.counts = layers, counts
        data = archive(folder/'weights.pt')
        self.params = {key: tuple(v.to(device) for v in state)
                       for key, state in data.items() if key[0] <= len(layers)}
        torch.set_num_threads(1)
        self.pool = ThreadPoolExecutor(max_workers=WORKERS)
        self.profile = dict(workers=WORKERS, calls=[])
        self.cache = {}

    @torch.no_grad()
    def restore(self, observed, variance, mode, sample):
        tick = time.monotonic()
        y, live = pad_blocks(observed, self.counts)
        out = torch.empty_like(y)
        frames = {}
        for k, layer in enumerate(self.layers, 1):
            part = y[..., section(k)]
            method = mode if k > 1 else 'current'
            # 同一属性收包在两个接收条件下首段相同。第二份坐标包也沿用首份属性噪声。
            key = k, method, sample
            if key in self.cache:
                axes, valid = (t.to(observed.device) for t in self.cache[key])
            else:
                features, valid = observations(y[..., input_slice(k, method)], live)
                weight, bias = self.params[k, method]
                pool = self.pool if self.metadata['profiles'][str(k)]['chunk'] else None
                axes = leading_frame(features @ weight+bias, part.size(-1), pool)
                if k == 1 or sample == 0:
                    self.cache[key] = (axes.cpu(), valid.cpu())
                del features
            _, mean, count = grouped(part, live)
            if k == 1:
                _, ratio = layer.decide(mean, count, variance)
            else:
                ratio = torch.full_like(count, FIXED)
            out[..., section(k)] = known_map(part, live, layer.basis[:, :layer.rank],
                                             axes, ratio, variance)[0]
            frames[k] = (axes, ratio, valid)
        self.profile['calls'].append(dict(mode=mode, blocks=len(y), seconds=time.monotonic()-tick))
        return out[live], frames

    def metrics(self, estimated, truth):
        """接收已结束。按真实低能量和其余方向分别统计落在估计空间中的比例。"""
        measures = {}
        for k, (axes, ratio, valid) in estimated.items():
            ref = truth[k]
            mass = (ref['energy'].mT @ axes).square().sum(-1)
            prior = (ref['energy'].mT @ self.params[k, 'prior'][0]).square().sum(-1)
            low = ref['energy_low']
            good = valid[..., None].expand_as(mass)
            values = {}
            for name, mask in (('low', good & low), ('high', good & ~low), ('all', good)):
                values[name] = float((mass*mask).sum()/mask.sum().clamp_min(1))
                values['prior_'+name] = float((prior*mask).sum()/mask.sum().clamp_min(1))
            values['ratio_mae'] = float((ratio-ref['ratio']).abs()[valid].mean())
            measures[k] = values
        return measures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    calibrate(parser.parse_args().job, torch.device('cuda'))
