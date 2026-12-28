"""只用三个训练场景拟合分段公共矩阵，并构造同范数的四种 q1 虚拟更新。"""
import argparse
from pathlib import Path

import torch

from .online_geometry_training import digest, load, write
from .power_cross import ENDPOINTS, VERSION, comparison_steps, shared_maps
from .progressive_power import TRAIN
from .value_experiment import save


def gradient_stats(values):
    """以整个场景为单位记录梯度的一致性，并对四次独立噪声检查符号稳定性。"""
    v = values.double()
    mean = v.mean(1)
    unit = torch.nn.functional.normalize(mean)
    norms = mean.norm(dim=1)
    draws = torch.nn.functional.normalize(v, dim=-1)
    cos = torch.einsum('itd,jtd->tij', draws, draws)
    return dict(norms=norms.tolist(), cosine=(unit @ unit.T).tolist(),
                negative_draws=(cos < 0).sum(0).tolist(), draw_cosine=cos.tolist())


def overlap(payload):
    """只对高斯行和块边界相同的整档比较局部子空间，按目标渲染能量加权。"""
    tables = {}
    bases = {}
    for key, entry in payload.items():
        gram = entry['gram'].flatten(0, 1)
        chosen = entry['chosen'].flatten(0, 1)
        total = gram.diagonal(dim1=-2, dim2=-1).double().sum()
        if total <= 0 or not torch.isfinite(total):
            raise ValueError('q1 差异子空间无有效响应')
        e, u = torch.linalg.eigh(gram)
        bases[key] = u[:, :, -4:].contiguous()
        tables[key] = dict(total=float(total), top4=float(e[:, -4:].double().sum()/total),
                           chosen=float(((gram @ chosen)*chosen).double().sum()/total),
                           response_by_tier=torch.tensor([v['q1_trace_by_tier'] for v in entry['stats']],
                                                        dtype=torch.float64).sum(0).tolist())
    for key in ENDPOINTS[:3]:
        gram = payload[key]['gram'].flatten(0, 1)
        w = gram.diagonal(dim1=-2, dim2=-1).double().sum(-1)
        axes = bases[key]
        for other in ENDPOINTS[:3]:
            u = bases[other]
            alignment = (axes.transpose(1, 2) @ u).square().sum((1, 2))/4
            tables[key][other] = dict(capture=float(((gram @ u)*u).double().sum()/w.sum()),
                                     alignment=float((alignment*w).sum()/w.sum()))
    return tables


def audit(payload, scene):
    first = payload['q1']
    p = first['plan']
    for key, obj in payload.items():
        v = obj['plan']
        if (v['check'] != VERSION or v['scene'] != scene or v['endpoint'] != key
                or v['stage'] != (3 if key == 'mixed' else int(key[-1]))
                or v['layout'] != ('mixed' if key == 'mixed' else 'uniform')
                or v['training_views'] != p['training_views'] or v['training_draws'] != p['training_draws']
                or v['geometry_draw'] != p['geometry_draw'] or v['prefix'][0] != p['prefix'][0]
                or set(v['training_views']) & set(v['views']) or set(v['training_draws']) & set(v['draws'])
                or v['geometry_draw'] in v['draws'] or not torch.equal(first['origin'], obj['origin'])):
            raise ValueError('不同终点权重、训练场景、视角、配对或布局不符')
        if key != 'mixed' and (v['q1_ids'] != p['q1_ids'] or obj['gram'].shape != first['gram'].shape):
            raise ValueError('整档 q1 高斯行不一一对应')


def fit(root):
    torch.set_num_threads(4)
    output = root/'fit'
    output.mkdir(exist_ok=True, parents=True)
    records, statistics, gradients = {}, {}, []
    origin = None
    summary = dict(version=VERSION, endpoints=list(ENDPOINTS), fit_scenes=list(TRAIN),
                   objective='训练视角平均负源图 PSNR，场景等权', step_relative=.001,
                   moments='块按响应迹加权，场景等权，按层拟合。混档只用于 q1 梯度。', scenes={})
    for scene in TRAIN:
        paths = {k: root/'probe'/scene/k/'probe.pt' for k in ENDPOINTS}
        payload = {k: load(path) for k, path in paths.items()}
        audit(payload, scene)
        current = payload['q1']['origin']
        model = payload['q3']['plan']
        if origin is None:
            origin = current
            summary.update(prefix=model['prefix'], base=model['base'])
        if not (torch.equal(current, origin) and all(
                obj['plan'][k] == summary[k][:obj['plan']['stage']] for obj in payload.values()
                for k in ('prefix', 'base'))):
            raise ValueError('不同场景的保护模型或 G2 底座不同')
        values = torch.stack([obj['gradient'] for obj in payload.values()])
        gradients.append(values)
        records[scene] = {k: digest(v) for k, v in paths.items()}
        for k in ENDPOINTS[:3]:
            statistics[k] = statistics.get(k, 0.) + payload[k]['moments']/len(TRAIN)
        entry = dict(gradient=gradient_stats(values), projection=overlap(payload),
                     q1_code_identical=len({payload[k]['plan']['q1_hash'] for k in ENDPOINTS[:3]}) == 1)
        summary['scenes'][scene] = entry
        print(scene, 'q1 cosine', entry['gradient']['cosine'][0], flush=True)
        sizes = payload['q1']['names']
        del payload
    values = torch.stack(gradients).mean(0)
    steps, cos = comparison_steps(dict(zip(ENDPOINTS, values.mean(1))), origin, summary['step_relative'])
    summary.update(cosine=cos, gradient=gradient_stats(values), gradient_by_head={}, spectra={}, files=records)
    heads = {}
    offset = 0
    for name, count in sizes.items():
        heads.setdefault(name.split('.')[0], []).append(values[:, :, offset:offset+count])
        offset += count
    for head, parts in heads.items():
        summary['gradient_by_head'][head] = gradient_stats(torch.cat(parts, -1))
    maps = {}
    for k, (c, s) in statistics.items():
        maps[k] = shared_maps(c, s)
        summary['spectra'][k] = {mode: dict(ratio=float(torch.linalg.cond(t)),
                                          predicted=float((t @ c @ t.T).trace()*
                                                          torch.linalg.solve(t.T @ t, s).trace()))
                                 for mode, t in maps[k].items()}
    print('q1 gradient cosine', cos, 'A matrices', summary['spectra'], flush=True)
    save(output/'bundle.pt', dict(version=VERSION, origin=origin, steps=steps, matrices=maps,
                                 moments=statistics, prefix=summary['prefix'], base=summary['base']))
    summary['bundle_sha256'] = digest(output/'bundle.pt')
    write(output/'complete.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    fit(parser.parse_args().results)
