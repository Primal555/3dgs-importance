"""以共享排序为起点，固定 B80 的 q0 和各原块档位数，只训练两种升档修正。"""
import argparse
from pathlib import Path
import random
import time

import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import make_policy, specs_for, start
from .context_exchange import group_ids, labels
from .context_joint_experiment import deliver
from .context_keep import ContextKeep, original_order
from .context_search_experiment import directional
from .displacement_evaluation import reference_views
from .displacement_experiment import base_args
from .online_geometry_scene import sources
from .online_geometry_training import digest, load, read, write
from .priority_residual import PriorityResidual, candidates, features, fit, layout, priority_map
from .value_cross_experiment import archived_e
from .value_experiment import TRAIN, assess, codec, save


def training_specs(scene, seed):
    names = random.Random(seed).sample(scene.record['train_view_names'], 32)
    if set(names).intersection(scene.record['validation_view_names']+scene.record['test_view_names']):
        raise ValueError('训练视角与评估交叉')
    first = 1730000000+TRAIN.index(scene.name)*1000000
    return names, [first+8192*i for i in range(3)]


def summarize_pairs(pair, gain, gap, radius):
    info = {}
    for k, name in enumerate(('q12', 'q23')):
        take = pair[:, 3] == k
        y = gain[take]
        info[name] = dict(pairs=int(take.sum()), visible=int(y.any(1).sum()),
                          positive=int((y.mean(1) > 0).sum()), unanimous=int((y > 0).all(1).sum()),
                          conflict=int(((y > 0).any(1) & (y < 0).any(1)).sum()),
                          reachable=int((gap[take] > -2*radius).sum()))
    return info


@torch.no_grad()
def collect(scene, model, attr, config, objective, base, score, fields, folder, seed, batch, radius):
    names, draws = training_specs(scene, seed)
    lookup, ref = scene.views(selected=names)
    cameras = [lookup[n] for n in names]
    options = list(candidates(base, score, seed))
    groups = []
    for q, _ in options:
        if AllocationUses(scene, original_order(scene, q), 3).fields != fields:
            raise ValueError('交换改变了分项成本')
        groups.append(group_ids(base, q))
    print(scene.name, 'pairs', [len(ix) for _, ix in options], 'views', len(names), flush=True)

    def receive(q, draw):
        return deliver(model, attr, scene, q, draw, config.attribute_batch, clean=False,
                       encode_batch=batch, decode_batch=batch)[0]

    by_draw = []
    for i, draw in enumerate(draws):
        # 所有候选共享同一份基准收包和相机。各原块的 q0 不动，纯语义照片项抵消。
        before = None
        chunks = []
        for j, ((q, ix), ids) in enumerate(zip(options, groups)):
            path = folder/f'draw_{i}_option_{j}.pt'
            meta = dict(draw=draw, views=names, base=tier_hash(base), candidate=tier_hash(q),
                        fields=fields)
            if not path.exists():
                begin = time.monotonic()
                if before is None:
                    before = receive(base, draw)
                after = receive(q, draw)
                # 两套完整收包在渲染端的双端方向导数，估计每块唯一一对点的交换收益。
                delta = directional(before, after, ids, 2*len(base), cameras, ref, objective, clean=False)
                gain = labels(delta[None])[0, :, 1]
                del after
                if gain[~(base != q).any(1)].count_nonzero():
                    raise ValueError('未干预的块出现收益标签')
                save(path, dict(meta=meta, ix=ix, gain=gain[ix[:, 0]]))
                print(scene.name, 'draw', i+1, 'option', j+1, 'seconds', round(time.monotonic()-begin, 2),
                      'peak MiB', round(torch.cuda.max_memory_allocated()/2**20), flush=True)
            row = load(path)
            if row['meta'] != meta or not torch.equal(row['ix'], ix):
                raise ValueError('缓存的配对实验条件不一致')
            chunks.append(row['gain'])
        del before
        by_draw.append(torch.cat(chunks))
    pair = torch.cat([ix for _, ix in options])
    r, lo, hi, head = pair.T
    gap = score[r, lo]-score[r, hi]
    gain = torch.stack(by_draw, 1)
    stats = summarize_pairs(pair, gain, gap, radius)
    write(folder/'training.json', dict(views=names, draws=draws, **stats))
    print(scene.name, stats, flush=True)
    return pair, gap, head, gain


def report(base, adjusted, prior, point, folder, origin):
    if (prior['uses'] != point['uses'] or prior['tiers'] != point['tiers']
            or abs(prior['clean_source_psnr']-point['clean_source_psnr']) > .001
            or abs(prior['clean_photo_psnr']-point['clean_photo_psnr']) > .001):
        raise ValueError('名额、账本或纯语义对照不一致')
    keys = ('source_psnr', 'photo_psnr')
    diffs = []
    for i in range(3):
        a, b = [read(p/f'{i}.json') for p in (origin, folder)]
        if a['fields'] != b['fields'] or a['draw'] != b['draw']:
            raise ValueError('实发分项或噪声未配对')
        diffs.append({k: b['received'][k]-a['received'][k] for k in keys})
    movement = torch.bincount((4*base+adjusted)[base > 0], minlength=16).reshape(4, 4)
    return dict(baseline=prior, corrected=point, positive_transitions=movement[1:, 1:].tolist(),
                changed=int((base != adjusted).sum()), per_draw=diffs,
                difference={k: point[k]-prior[k] for k in (*keys, 'distortion', 'uses')})


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.manual_seed(args.seed)
    args.phase = 'fit'
    model, attr, records, config, objective, identity = codec(args, TRAIN)
    old = read(args.center_run/'plan.json')
    ck, archived = load(args.old_budget), read(args.cross/'plan.json')
    if (identity != archived['identity'] or digest(args.old_budget) != old['policy_sha256']
            or list(ck['gaps']) != old['gaps'] or old['policy_sha256'] != archived['old_sha256']
            or archived['ply'] != {s: rec['ply_sha256'] for s, rec in records.items()}):
        raise ValueError('旧排名、验证对照和收发链路不匹配')
    frozen = ContextKeep()
    frozen.load_state_dict(ck['policy'])
    frozen.to(args.device).eval().requires_grad_(False)
    # 两个分界之间至少相隔第二个门槛间距，各点修正严格小于该距离的四分之一。
    radius = .24*old['gaps'][1]
    plan = dict(version='priority_residual_v1', identity=identity, priority_sha256=old['policy_sha256'],
                archive_plan=digest(args.cross/'plan.json'), scenes=list(TRAIN), snr_db=10., fraction=.8,
                seed=args.seed, epochs=20, supervision='paired block directional derivative, one swap per block',
                draws=3, views=32, train_batch=args.train_batch, radius=radius, split='validation')
    previous = args.replicated_from
    if previous is not None:
        from .priority_panels import PANELS, DRAWS, VIEWS
        if read(previous/'plan.json') != plan or not (previous/'complete.json').is_file():
            raise ValueError('首轮配对训练的版本、种子、链路或批量不匹配')
        plan.update(version='priority_residual_panels_v2', views=PANELS*VIEWS,
                    draws=PANELS*DRAWS, views_per_draw=VIEWS, panels=PANELS,
                    prior_run=str(previous.resolve()), prior_model=digest(previous/'model.pt'),
                    targets='agreement between independent balanced halves, fallback to frozen pair logits')
    start(args, plan)
    scenes, samples = {}, []
    for index, scene in enumerate(sources(args.manifest, args.root, records)):
        folder = args.out/scene.name
        folder.mkdir(exist_ok=True)
        policy, ref, _ = make_policy(scene, attr, frozen, config, old)
        cap = ref*80//100
        first = policy.own.project(old['gaps'], cap)
        ranking = policy.contextual(first[0])
        base = ranking.layout(ranking.project(old['gaps'], cap))
        score = priority_map(ranking)
        if not torch.equal(layout(base, score, score.new_zeros(*base.shape, 2)), base):
            raise ValueError('零修正未复现旧版排序')
        original = original_order(scene, base)
        fields = AllocationUses(scene, original, 3).fields
        origin = args.cross/scene.name/'A'
        if tier_hash(original) != read(origin/'summary.json')['tier_sha256'] or sum(fields.values()) > cap:
            raise ValueError('基础排序未复现 A 组名单或超过预算')
        print(scene.name, 'baseline matched', sum(fields.values()), flush=True)
        inputs = (scene, model, attr, config, objective, base, score, fields, folder,
                  args.seed+index, args.train_batch, radius)
        if previous is not None:
            from .priority_cache import collect_panels
            pair, gap, head, gain = collect_panels(*inputs, training_specs(scene, args.seed+index),
                                                  previous, args.memory_fraction)
        else:
            pair, gap, head, gain = collect(*inputs)
        x = torch.cat([features(policy.data, base, score, slice(i, i+48))
                       for i in range(0, len(base), 48)])
        r, a, b, _ = pair.T
        samples.append((torch.stack((x[r, a], x[r, b]), 1), gap, head, gain))
        scenes[scene.name] = scene, base, score, x, ref, fields
        del policy, ranking
    dataset = [torch.cat(items) for items in zip(*samples)]
    net = fit(*dataset, radius, args.seed, args.device, epochs=plan['epochs'],
              replicated=previous is not None)
    save(args.out/'model.pt', dict(plan=plan, state=net.state_dict(), input_dim=dataset[0].size(-1)))
    results = {}
    for name, (scene, base, score, x, ref, fields) in scenes.items():
        correction = torch.cat([net(chunk.to(args.device)).cpu() for chunk in x.split(64)])
        adjusted = layout(base, score, correction)
        if AllocationUses(scene, original_order(scene, adjusted), 3).fields != fields:
            raise ValueError('修正后实发预算发生变化')
        specs = specs_for(scene, 'validation', config, 3)
        origin = args.cross/name/'A'
        prior = archived_e(origin, original_order(scene, base), fields, specs, ref)
        folder = args.out/name/'adjusted'
        print(name, 'changed', int((adjusted != base).sum()), flush=True)
        if torch.equal(adjusted, base):
            results[name] = report(base, adjusted, prior, prior, origin, origin)
        else:
            measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
            point = assess(folder, model, attr, scene, adjusted, specs, config, objective, measure, ref*80//100, ref)
            results[name] = report(base, adjusted, prior, point, folder, origin)
            del measure
        if previous is not None:
            first = read(previous/'complete.json')['results'][name]
            if first['baseline'] != prior:
                raise ValueError('首轮和本轮验证对照不一致')
            current = results[name]['corrected']
            results[name]['minus_v1'] = {k: current[k]-first['corrected'][k] for k in
                                         ('uses', 'source_psnr', 'photo_psnr', 'distortion')}
            print(name, 'vs first residual', results[name]['minus_v1'], flush=True)
        print(name, results[name]['difference'], flush=True)
        write(args.out/'progress.json', results)
    write(args.out/'complete.json', dict(results=results))
    print('priority residual complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'center-run', 'gain-checkpoint', 'cross', 'old-budget'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--memory-fraction', type=float, default=.5)
    parser.add_argument('--train-batch', type=int, default=192)
    parser.add_argument('--seed', type=int, default=19341)
    parser.add_argument('--replicated-from', type=Path,
                        help='第一版完整 run 目录。启用三组训练视角与每对十二次噪声的重复监督')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
