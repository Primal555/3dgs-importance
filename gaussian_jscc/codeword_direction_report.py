"""对同点双属性实验按高斯聚类，比较发送方向与渲染可辨识性。"""
import argparse
import json
from math import erfc
from pathlib import Path

import numpy as np


def measurements(data, scene):
    # 同一候选的误判按其实际噪声试次计数，交叉配对只用于测量顺序翻转。
    image = data['image'].astype(float)
    wave = data['wave'][:, 0].astype(float)
    if np.any(image[:, :2] <= 0) or np.any(wave[:, :2] <= 0):
        raise ValueError('零向量没有可比较的方向')
    p = data['projection'].astype(float)
    margins = (p-.5)*np.array([-1., 1.])
    miss = (margins < 0)+.5*(margins == 0)
    mse = data['source_mse'].astype(float).mean(-1)
    left, right = np.where(~np.eye(len(p)-1, dtype=bool))
    reversed_order = p[1+left, :, 0] > p[1+right, :, 1]
    normal = np.square(wave[:, :2]).sum(-1)
    np.testing.assert_allclose(normal-2*wave[:, 0]*wave[:, 1]*wave[:, 2], wave[:, 3],
                               atol=2.e-6, rtol=2.e-4)
    # 固定两种变化的范数，仅将余弦置零。此值只用于理想二选一对照。
    orthogonal = .5*np.vectorize(erfc)(.5*np.sqrt(10.*normal))
    origin = .5*np.vectorize(erfc)(.5*np.sqrt(10.)*wave[:, :2])
    row, a, b = data['ids'].T
    return dict(scene=np.full_like(row, scene), row=row, a=a, b=b, block=data['blocks'],
                cosine=wave[:, 2], own_cosine=data['wave'][:, 1, 2], image_cosine=image[:, 2],
                norms=wave[:, :2], image_norms=image[:, :2], image_sq=image[:, 3],
                p=data['oracle'], orthogonal=orthogonal, origin_clear=(origin < .01).all(-1),
                clean=(margins[0] > 0).all(-1),
                clean_miss=miss[0].mean(-1), miss=miss[1:].mean((0, 2)),
                flips=reversed_order.mean(0), increase=mse[1:].mean(0)-mse[0],
                clean_mse=mse[0], noisy_mse=mse[1:].mean(0))


def slope(x, outcome, controls, cluster):
    """余弦增加 0.1 对应的线性变化。区间使用按高斯聚类的 CR1 稳健标准误。"""
    design = np.column_stack((controls, x))
    beta, _, rank, _ = np.linalg.lstsq(design, outcome, rcond=None)
    unique, ids = np.unique(cluster, return_inverse=True)
    n, g = len(x), len(unique)
    residual = x-controls @ np.linalg.lstsq(controls, x, rcond=None)[0]
    energy = residual @ residual
    if n <= rank or g < 2 or energy < 1.e-14:
        return None
    influence = residual*(outcome-design @ beta)/energy
    total = np.bincount(ids, weights=influence)
    se = np.sqrt((total @ total)*g/(g-1)*(n-1)/(n-rank))
    return dict(per_0p1=float(.1*beta[-1]), approx95=(.1*(beta[-1]+1.96*se*np.array([-1., 1.]))).tolist())


def association(rows, mask):
    """同场景、同属性组合内控制变化幅度及源图方向，保留每个高斯上的相关性。"""
    d = {k: v[mask] for k, v in rows.items()}
    if not len(d['scene']):
        return None
    groups = np.stack([d[k] for k in ('scene', 'a', 'b')], 1)
    _, group = np.unique(groups, axis=0, return_inverse=True)
    _, point = np.unique(np.stack((d['scene'], d['block']), 1), axis=0, return_inverse=True)
    controls = np.column_stack((np.eye(group.max()+1)[group], np.log(d['norms']),
                                np.log(d['image_norms']), d['image_cosine']))
    return dict(pairs=len(group), points=int(point.max()+1),
                **{name: slope(d['cosine'], d[name], controls, point)
                   for name in ('miss', 'flips', 'increase')})


def describe(d):
    c = d['cosine']
    valid = d['clean']
    clear = d['origin_clear']
    both = valid & clear

    def conditional(key):
        return float(d[key][valid].mean()) if valid.any() else None

    return dict(pairs=len(c), points=len(set(zip(d['scene'], d['block']))),
                median_cosine=float(np.median(c)), max_cosine=float(c.max()), min_cosine=float(c.min()),
                abs_cosine_p50_p90_p99=np.quantile(abs(c), [.5, .9, .99]).tolist(),
                own_abs_cosine_p50_p90_p99=np.quantile(abs(d['own_cosine']), [.5, .9, .99]).tolist(),
                over_0p5=int((c > .5).sum()), below_neg0p5=int((c < -.5).sum()),
                mean_ideal_error=float(d['p'].mean()), ideal_over_0p1=int((d['p'] > .1).sum()),
                clear_vs_original=int(clear.sum()), newly_ambiguous=int((clear & (d['p'] >= .01)).sum()),
                max_error_when_clear=float(d['p'][clear].max()) if clear.any() else None,
                clear_and_clean=int(both.sum()),
                awgn_error_if_clear_and_clean=float(d['miss'][both].mean()) if both.any() else None,
                mean_orthogonal_error=float(d['orthogonal'].mean()),
                mean_potential_decrease=float(np.maximum(d['p']-d['orthogonal'], 0).mean()),
                clean_correct=int(valid.sum()), awgn_error_if_clean=conditional('miss'),
                independent_flip_if_clean=conditional('flips'),
                clean_mse=float(d['clean_mse'].mean()), noisy_mse=float(d['noisy_mse'].mean()))


def summarize(folder):
    meta = json.loads((folder/'plan.json').read_text(encoding='utf8'))
    names = list(meta['pair_hashes'])
    tiers = {}
    for q in range(1, meta['tier']+1):
        inputs = []
        for i, scene in enumerate(names):
            with np.load(folder/f'{scene}_q{q}.npz') as data:
                inputs.append(measurements(data, i))
        tiers[q] = {k: np.concatenate([d[k] for d in inputs]) for k in inputs[0]}
        for k in ('scene', 'block', 'row', 'a', 'b', 'image_sq'):
            np.testing.assert_array_equal(tiers[q][k], tiers[1][k])
    common = np.logical_and.reduce([d['clean'] for d in tiers.values()])
    return {f'q{q}': dict(overall=describe(d),
                         by_scene={s: describe({k: v[d['scene'] == i] for k, v in d.items()})
                                   for i, s in enumerate(names)},
                         common_clean=describe({k: v[common] for k, v in d.items()}) if common.any() else None,
                         all_pairs=association(d, np.ones_like(common)),
                         clean_correct_pairs=association(d, d['clean']))
            for q, d in tiers.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder), indent=2, allow_nan=False))
