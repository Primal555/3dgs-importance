"""在冻结的 G2 码字和独立验证响应上检查组内低能量方向。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import torch

from .independent_direction import pad_blocks
from .jacobian_axis import trace
from .jacobian_axis_fit import check_plans
from .jacobian_axis_probe import fingerprint
from .mean_direction_model import grouped
from .online_geometry_training import digest, read, write
from .progressive_power import STAGES, TRAIN, section
from .value_experiment import save


VERSION = 'g2_low_energy_v1'
ZERO_REL = 1.e-12


def archive(path):
    return torch.load(path, weights_only=True, mmap=True, map_location='cpu')


def centered(code, live):
    x, mu, n = grouped(code, live)
    valid = live.unflatten(1, x.shape[1:3])
    return (x-mu.unsqueeze(2)).masked_fill(~valid[..., None], 0.), n


def spectrum(diff, count, variance, frame=None):
    """功率以保护前每个差异自由度计算。限制在选中空间内时只旋转基，不改变投影。"""
    if variance <= 0:
        raise ValueError('需要正的标称实分量噪声方差')
    x = diff if frame is None else diff @ frame
    gram = x.mT @ x
    lam, u = torch.linalg.eigh(gram)
    if frame is not None:
        u = frame @ u
    valid = (count > 1).expand_as(lam)
    null = valid & (lam <= ZERO_REL*diff.square().sum((-1, -2))[..., None])
    low = valid & (lam <= variance*(count-1))
    return u, valid, null, low, lam.clamp_min(0.)


def bands(u, valid, null, low, energy, response):
    # 方向在干净码字上固定。此处首次读取未参与选向的验证视角响应。
    weight = ((response @ u)*u).sum(-2)
    def totals(mask):
        return torch.stack([mask.sum().double(), (mask*energy).sum(), (mask*weight).sum()])
    return torch.stack([totals(mask) for mask in (valid, null, low, valid & ~low)])


def band_alignment(reference, selected):
    """选中方向也可能部分落在完整差异矩阵的零空间。统计平均投影长度平方。"""
    basis, _, null_full, low_full, _ = reference
    u, valid, null, low, _ = selected
    projections = (basis.mT @ u).square()
    p = (projections*null_full.unsqueeze(-1)).sum(-2)
    q = (projections*low_full.unsqueeze(-1)).sum(-2)
    return torch.stack([torch.stack([(p*m).sum(), (q*m).sum()])
                        for m in (valid, null, low, valid & ~low)])


def fractions(summary, full, overlaps=None):
    total = summary[0].clamp_min(1.e-100)
    result = {}
    for key, row in zip(('all', 'null', 'low', 'high'), summary, strict=True):
        result[key] = dict(count=int(row[0]), dimension_share=float(row[0]/total[0]),
                           energy_share=float(row[1]/total[1]), response_share=float(row[2]/total[2]),
                           coverage=float(row[2]/full[2]), signal_fraction=float(row[1]/full[1]))
    if overlaps is not None:
        for item, proj in zip(result.values(), overlaps, strict=True):
            if item['count']:
                item.update(null_projection=float(proj[0]/item['count']),
                            low_projection=float(proj[1]/item['count']))
    return result


def analyze(job, scene, *, workers=8, chunk=48):
    start = time.monotonic()
    root = job/'source'
    folder = job/'split'/scene
    folder.mkdir(exist_ok=True, parents=True)
    fit = root/'fit'/scene
    report = read(fit/'complete.json')
    plans = {i: report['plans'][str(i)] for i in STAGES}
    check_plans(plans)
    master = plans[3]
    if master['scene'] != scene or digest(fit/'frames.pt') != report['sha256']:
        raise ValueError('前次选向归档不匹配')
    torch.set_num_threads(1)
    frames = archive(fit/'frames.pt')
    raw = archive(root/'probe'/scene/'q3'/'clean.pt')
    code = raw['code']
    if any(fingerprint(code[:, section(k)]) != master['hashes'][k-1] for k in STAGES):
        raise ValueError('干净码字不匹配')
    # 总复功率归一到 1。每个实分量的噪声方差为 1/(2*SNR)。
    variance = .5*10**(-master['snr_db']/10)
    counts = raw['counts']
    offsets = [0]+counts.cumsum(0).tolist()
    n = len(counts)
    grams = {}
    for t in STAGES:
        src = root/'probe'/scene/f'q{t}'
        if read(src/'complete.json') != plans[t]:
            raise ValueError('独立响应的观测记录发生变化')
        grams[t] = archive(src/'test.pt')['gram']
    output = {k: {} for k in STAGES}
    totals = {}

    @torch.no_grad()
    def one(first):
        torch.set_num_threads(1)
        end = min(first+chunk, n)
        ids = slice(first, end)
        x, live = pad_blocks(code[offsets[first]:offsets[end]].double(), counts[ids])
        parts, values = {}, {}
        for k in STAGES:
            sl = section(k)
            d, count = centered(x[..., sl], live)
            tests = {t: grams[t][ids, ..., sl, sl].double() for t in range(k, 4)}
            reference = spectrum(d, count, variance)
            for label in ('full', 'energy', 'network', 'pool'):
                frame = None if label == 'full' else frames[k][label][ids].double()
                spectrum_data = reference if frame is None else spectrum(d, count, variance, frame)
                u, _, _, low, _ = spectrum_data
                if label != 'full':
                    values[k, None, label] = band_alignment(reference, spectrum_data)
                if label in ('network', 'energy'):
                    parts[k, label] = u.float(), low
                for t, matrix in tests.items():
                    values[k, t, label] = bands(*spectrum_data, matrix)
                    if frame is None:
                        torch.testing.assert_close(values[k, t, label][0, 2],
                                                   (trace(matrix)*(count.squeeze(-1) > 1)).sum())
        return ids, parts, values

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ids, parts, stats in pool.map(one, range(0, n, chunk)):
            for (k, label), pair in parts.items():
                for tag, v in zip((label, label+'_low'), pair, strict=True):
                    if tag not in output[k]:
                        output[k][tag] = v.new_empty((n, *v.shape[1:]))
                    output[k][tag][ids] = v
            for key, value in stats.items():
                totals[key] = totals.get(key, 0.)+value
    rows = {}
    for (k, t, label), data in totals.items():
        if t is None:
            continue
        name = f'q{k}_at_q{t}'
        rows.setdefault(name, {})[label] = fractions(data, totals[k, t, 'full'][0],
                                                    totals.get((k, None, label)))
        if label != 'full':
            expected = report['axes'][name+'/'+label]['coverage']
            if abs(rows[name][label]['all']['coverage']-expected) > 2.e-5:
                raise ValueError('旋转前后敏感度覆盖不一致')
    save(folder/'bands.pt', output)
    record = dict(version=VERSION, scene=scene, variance=variance, null_relative=ZERO_REL,
                  workers=workers, chunk=chunk, blocks=n, rows=rows, frames=report['sha256'],
                  sha256=digest(folder/'bands.pt'), seconds=time.monotonic()-start)
    write(folder/'complete.json', record)
    print(scene, 'split seconds', round(record['seconds'], 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    args = parser.parse_args()
    for scene in TRAIN:
        analyze(args.job, scene)
