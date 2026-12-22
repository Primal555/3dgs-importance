"""合并配对属性检查和局部渲染复核。每场景、每属性等量入样。"""
import argparse
from pathlib import Path

import numpy as np

from .online_geometry_training import read, write


def mean(x):
    return float(np.mean(x)) if np.size(x) else None


def median(x):
    return float(np.median(x)) if np.size(x) else None


def render_stats(projection, oracle, raw, eligible):
    # 0 和 1 是两幅源图的坐标。比较同一次加噪以及不同试次的排序。
    signed = (projection-.5)*np.array([-1., 1.])
    misses = (signed < 0)+.5*(signed == 0)
    noisy = projection[1:]
    gap = noisy[..., 1]-noisy[..., 0]
    independent = (noisy[:, None, ..., 1]-noisy[None, :, ..., 0])[~np.eye(len(noisy), dtype=bool)]
    safe = oracle < .01
    return dict(pairs=oracle.size, oracle=mean(oracle),
                attribute_error=mean(raw[1:]), clean_error=mean(misses[0]), noisy_error=mean(misses[1:]),
                low_risk=int(safe.sum()), low_risk_clean_correct=int(eligible.sum()),
                low_risk_clean_correct_noisy_error=mean(misses[1:, eligible]),
                low_risk_clean_correct_attribute_error=mean(raw[1:, eligible]),
                raw_correct_among_misses=mean(raw[1:][misses[1:] == 1] == 0),
                clean_contrast=median(projection[0, ..., 1]-projection[0, ..., 0]),
                noisy_contrast=median(gap.mean(0)),
                paired_reversal=mean(gap < 0), independent_reversal=mean(independent < 0),
                independent_reversal_low_risk_clean_correct=mean(independent[:, eligible] < 0),
                noisy_midpoint_shift=median(abs(noisy.mean((0, -1))-.5)),
                noisy_std=median(noisy.std(0)))


def matches(risk, latent, effect, extra):
    """同一场景、同一属性内按语义变化平方和及源图 MSE 的对数就近匹配，可重复使用对照。"""
    pairs = []
    for hard, y, m, d in zip(risk, latent, effect, extra, strict=True):
        x = np.log2(np.c_[y, m].clip(min=1.e-27))
        for i in np.flatnonzero(hard & (y > 0) & (m > 0)):
            delta = abs(x-x[i])
            options = np.flatnonzero(~hard & (delta.max(1) <= 1.) & (y > 0) & (m > 0))
            if len(options):
                j = options[np.argmin((delta[options]**2).sum(1))]
                pairs.append([d[i], d[j], d[i]*np.sqrt(y[j]/y[i])])
    return pairs


def importance_comparison(files, fields, level):
    """每个场景和属性内按整块 latent 变化配对，同一条变化最多参与一次。"""
    pairs, correlations = [], []
    for data, _ in files:
        effect = data['mse']
        energy = data[f'q{level}_energy'].sum(-1)
        previous = data[f'q{level-1}_energy'].sum(-1) if level > 1 else 0
        distances = np.stack((np.sqrt(energy), np.sqrt(np.maximum(energy-previous, 0))), -1)
        for i, field in enumerate(fields):
            latent = np.sqrt(data[field+'_latent_sq'])
            m, d = effect[i], distances[i]
            ix = np.flatnonzero((m >= np.median(m)) & (m > 0) & (latent > 0) & (d > 0).all(-1))
            if len(ix) < 2:
                continue
            ranks = np.stack((d[ix, 0], latent[ix], m[ix])).argsort().argsort()
            correlations.append(np.corrcoef(ranks)[0, 1:])
            order = ix[np.argsort(latent[ix], kind='stable')]
            for a, b in order[:len(order)//2*2].reshape(-1, 2):
                if latent[b] > 1.1*latent[a]:
                    continue
                if m[a] > m[b]:
                    a, b = b, a
                if m[b] >= 4*m[a]:
                    pairs.append([m[b]/m[a], *(d[b]/d[a])])
    if not pairs:
        return dict(n=0)
    m, prefix, suffix = np.asarray(pairs).T
    return dict(n=len(m), median_render_ratio=median(m), median_code_ratio=median(prefix),
                median_increment_ratio=median(suffix), larger_code_share=mean(prefix > 1),
                larger_increment_share=mean(suffix > 1),
                mean_rank_correlation_latent_render=np.mean(correlations, axis=0).tolist())


def report(files, fields, tiers):
    results = {}
    for level in range(1, tiers+1):
        k = f'q{level}_'
        prev = f'q{level-1}_'
        groups, paired = [], []
        for a, b in files:
            ix = np.argsort(-a['mse'], axis=1, kind='stable')[:, :a['mse'].shape[1]//4]
            row = np.arange(len(fields))[:, None]
            def at(key):
                return a[key][row, ix]
            np.testing.assert_array_equal(a['mse'], b['mse'])
            np.testing.assert_allclose(a[k+'energy'], b[k+'energy'], atol=1e-6, rtol=1e-4)
            if not np.all((b['chosen'][:, :, None] == ix[:, None, :]).any(-1)):
                raise ValueError('渲染样本不属于最高四分位')
            entry = dict(energy=at(k+'energy'), oracle=at(k+'oracle'),
                         errors=a[k+'errors'][:, row, ix, :],
                         image_oracle=a[k+'oracle'][row, b['chosen']],
                         image_raw=a[k+'errors'][:, row, b['chosen'], :])
            for part in ('projection', 'projection_field', 'projection_point'):
                if k+part in b:
                    entry[part] = b[k+part]
            if level > 1:
                delta = (entry['energy']-at(prev+'energy')).sum(-1)
                if delta.min() < -1e-5:
                    raise ValueError('加入增强段后码字平方距离减小')
                extra = np.sqrt(np.maximum(delta, 0.))
                hard = at(prev+'oracle') > .1
                entry.update(hard=hard, prev_errors=a[prev+'errors'][:, row, ix, :], extra=extra)
                latent = np.stack([a[f+'_latent_sq'] for f in fields])[row, ix]
                paired.extend(matches(hard, latent, at('mse'), extra))
            groups.append(entry)
        def join(key):
            return np.concatenate([g[key] for g in groups], axis=1)
        def trials(key):
            return np.concatenate([g[key] for g in groups], axis=2)
        energy, oracle, errors = join('energy'), join('oracle'), trials('errors')
        total, high = energy.sum(-1), oracle > .1
        frac = energy[total > 0]/total[total > 0, None]
        def stats(risk, e):
            return dict(pairs=risk.size, risk_count=int((risk > .1).sum()), mean_ideal_error=mean(risk),
                        attribute_clean_error=mean(e[0]), attribute_awgn_error=mean(e[1:]))
        result = stats(oracle, errors)
        result['visible_half_comparison'] = importance_comparison(files, fields, level)
        # 各回填范围共用同一名单，以整块无属性噪声时两候选图均判对为准。
        io, ir = join('image_oracle'), trials('image_raw')
        baseline = trials('projection')[0]
        eligible = (io < .01) & (baseline[..., 0] < .5) & (baseline[..., 1] > .5) & (ir[0] == 0).all(-1)
        renders = {part: render_stats(trials(part), io, ir, eligible)
                   for part in ('projection', 'projection_field', 'projection_point') if part in groups[0]}
        result.update(median_distance=median(np.sqrt(total)),
                      median_wave_energy_share=np.median(frac, axis=0).tolist(),
                      high_risk_awgn_error=mean(errors[1:, high]), rest_awgn_error=mean(errors[1:, ~high]),
                      by_field={f: stats(oracle[i], errors[:, i]) for i, f in enumerate(fields)},
                      renders=renders)
        if level > 1:
            hard = join('hard')
            result['previous_high_risk'] = dict(n=int(hard.sum()), recovered=int((hard & ~high).sum()),
                         old_error=mean(trials('prev_errors')[1:, hard]), new_error=mean(errors[1:, hard]),
                         extra_distance=median(join('extra')[hard]), rest_distance=median(join('extra')[~hard]))
            if paired:
                u, v, norm = np.asarray(paired).T
                result['matched'] = dict(n=len(paired), hard=median(u), control=median(v),
                                         hard_larger=mean(u > v), hard_larger_per_latent=mean(norm > v))
        results[f'q{level}'] = result
    return results


def summarize(first, second, names, local=None):
    ref, tst = [read(folder/'plan.json') for folder in (first, second)]
    keys = ('geometry', 'seed', 'trials', 'fields', 'pair_hashes')
    if any(ref[k] != tst[k] for k in keys):
        raise ValueError('接收条件、噪声试次或样本不一致')
    if local is not None:
        extra = read(local/'plan.json')
        if any(tst[k] != extra[k] for k in (*keys, 'batch', 'render_samples')):
            raise ValueError('回填条件不一致')
    results = {}
    for name in names:
        p, q = (read(folder/name/'plan.json') for folder in (first, second))
        if p['sha256'] != q['sha256']:
            raise ValueError('属性权重不同')
        data = {}
        for scene in ref['pair_hashes']:
            data[scene] = []
            for folder in (first, second):
                with np.load(folder/name/(scene+'.npz')) as file:
                    data[scene].append(dict(file))
            if local is not None:
                if read(local/name/'plan.json')['sha256'] != p['sha256']:
                    raise ValueError('回填权重不匹配')
                with np.load(local/name/(scene+'.npz')) as file:
                    target = data[scene][1]
                    np.testing.assert_array_equal(target['chosen'], file['chosen'])
                    for key in file.files:
                        if key.endswith(('_projection_field', '_projection_point')):
                            target[key] = file[key]
                        elif key in target:
                            np.testing.assert_allclose(target[key], file[key], atol=1e-6, rtol=1e-4)
        results[name] = dict(all_scenes=report(data.values(), ref['fields'], p['tier']),
                             by_scene={s: report([v], ref['fields'], p['tier']) for s, v in data.items()})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('attributes', 'renders', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--local', type=Path, help='独立回放相同试次的单属性与单点结果')
    args = parser.parse_args()
    write(args.out, summarize(args.attributes, args.renders, args.models, args.local))
