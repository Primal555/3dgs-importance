"""跨区域分配、重开联合训练及与固定名额 v2 的配对验证。"""
import numpy as np
import torch

from .context_allocation_cost import AllocationUses
from .context_curve_experiment import specs_for
from .context_keep import original_order
from .displacement_evaluation import reference_views
from .online_geometry_training import digest, load, read, write
from .priority_reallocation import AllocationDelta, allocate, fit, sender_inputs, supervision
from .value_experiment import assess, save


def changes(before, after, valid):
    if (before.shape != after.shape or after.shape != valid.shape or before[~valid].any()
            or after[~valid].any() or (after < 0).any() or (after > 3).any()):
        raise ValueError('对照布局不匹配')
    delta = torch.stack([((after >= k).long()-(before >= k).long()).sum(1) for k in (1, 2, 3)], 1)
    return dict(transitions=torch.bincount(4*before[valid]+after[valid], minlength=16).view(4, 4).tolist(),
                changed=int((before != after).sum()), reopened=int(((before == 0) & (after > 0)).sum()),
                dropped=int(((before > 0) & (after == 0)).sum()),
                blocks_rebudgeted=int(delta.any(1).sum()), by_prefix=[
                    dict(blocks=int(d.count_nonzero()), gained=int(d.clamp_min(0).sum()),
                         released=int((-d).clamp_min(0).sum())) for d in delta.T])


def compare(prior, result, old_dir, new_dir):
    keys = ('source_psnr', 'photo_psnr')
    diff = []
    for i in range(result['trials']):
        a, b = [read(p/f'{i}.json') for p in (old_dir, new_dir)]
        if (a['draw'] != b['draw'] or a['snr_db'] != b['snr_db']
                or any(sum(x['fields'].values()) != x['measured_uses'] for x in (a, b))):
            raise ValueError('验证噪声或账本不一致')
        x, y = [z['received']['views'] for z in (a, b)]
        if [v['name'] for v in x] != [v['name'] for v in y]:
            raise ValueError('验证相机不匹配')
        diff.append([[v[k]-u[k] for k in keys] for u, v in zip(x, y)])
    d = np.asarray(diff)
    fields = (*keys, 'clean_source_psnr', 'clean_photo_psnr', 'distortion', 'uses', 'attributes',
              'gain', 'geometry')
    if not np.allclose(d.mean((0, 1)), [result[k]-prior[k] for k in keys], atol=1.e-7):
        raise ValueError('逐视角差值与整体汇总不一致')
    return dict(delta={k: result[k]-prior[k] for k in fields}, draws=d.mean(1).tolist(),
                improved_views=(d.mean(0) > 0).sum(0).tolist())


@torch.no_grad()
def train_and_compare(args, model, attr, config, objective, plan, scenes):
    device = attr.attr_mean.device
    data, features, hashes = [], {}, {}
    for name, (_, inputs, base, bids, _, _, evidence) in scenes.items():
        x = sender_inputs(inputs, base, device)
        features[name] = x
        labels, stats = supervision(base, inputs.valid, bids, evidence, plan['radius'])
        data.append((x, inputs.valid, labels))
        hashes[name] = digest(args.out/name/'feedback.pt')
        write(args.out/name/'training.json', dict(views=evidence['views'], **stats))
        print(name, 'training', stats, flush=True)
    path = args.out/'model.pt'
    if path.exists():
        ck = load(path)
        if ck['plan'] != plan or ck['hashes'] != hashes:
            raise ValueError('断点中的训练计划或反馈不一致')
        net = AllocationDelta(ck['input_dim'], plan['radius'])
        net.load_state_dict(ck['state'])
        net.to(device).eval()
    else:
        net = fit(data, plan['radius'], plan['seed'], device, epochs=plan['epochs'])
        save(path, dict(plan=plan, input_dim=len(net.center), state=net.state_dict(), hashes=hashes))
    results = {}
    for name, (scene, inputs, base, bids, ref, baseline, evidence) in scenes.items():
        folder = args.out/name
        cap = ref*80//100
        layouts = allocate(net, features[name], bids, inputs.valid, base, cap, plan['gaps'])
        origin = args.previous/name/'adjusted'
        specs = specs_for(scene, 'validation', config, plan['trials'])
        if set(sum(evidence['views'], [])).intersection(specs[0].views):
            raise ValueError('验证使用了训练视角')
        record = results[name] = dict(baseline=baseline)
        measure = reference_views(scene, specs[0], device, objective=objective, only_spec=True)
        for key, (q, used) in layouts.items():
            if key == 'across' and not torch.equal(q > 0, base > 0):
                raise ValueError('跨块升档改变了保留集合')
            fields = AllocationUses(scene, original_order(scene, q), 3).fields
            if sum(fields.values()) != used or not 0 < used <= cap:
                raise ValueError('全场前缀预算与整包账本不一致')
            movement = changes(base, q, inputs.valid)
            print(name, key, movement, 'uses', used, 'cap', cap, flush=True)
            result = assess(folder/key, model, attr, scene, q, specs, config, objective, measure, cap, ref)
            if (result['uses'] != used or any(read(folder/key/f'{i}.json')['fields'] != fields
                                              for i in range(len(specs)))):
                raise ValueError('验证实发多路开销不匹配')
            if key == 'across' and any(abs(result[k]-baseline[k]) > .001 for k in
                                       ('clean_source_psnr', 'clean_photo_psnr')):
                raise ValueError('固定保留名单时纯语义监督发生改变')
            row = record[key] = dict(result=result, movement=movement,
                                     vs_v2=compare(baseline, result, origin, folder/key))
            if key == 'joint':
                row['vs_across'] = compare(record['across']['result'], result, folder/'across', folder/key)
            print(name, key, 'vs v2', row['vs_v2']['delta'], flush=True)
            write(args.out/'progress.json', results)
        del measure
    write(args.out/'complete.json', dict(results=results))
    print('reallocation complete', flush=True)
