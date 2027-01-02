"""在同一份分配器和冻结的坐标、属性 JSCC 上，逐步开放跨块升档和可恢复删点。"""
import argparse
from pathlib import Path

import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import make_policy, specs_for, start
from .context_keep import ContextKeep, original_order
from .displacement_experiment import base_args
from .online_geometry_scene import sources
from .online_geometry_training import digest, load, read, write
from .priority_interventions import collect
from .priority_residual import PriorityResidual, features, layout, priority_map
from .value_cross_experiment import archived_e
from .value_experiment import TRAIN, codec, save


@torch.no_grad()
def anchor(policy, old, ref, residual, device, *, percent=80):
    """全场首选与上下文修正沿用原始排序。v2 输出给每个点的两次升档分别加分。"""
    return anchor_for_cap(policy, old, ref*percent//100, residual, device)


@torch.no_grad()
def anchor_for_cap(policy, old, cap, residual, device):
    """直接使用整数复信道预算，避免换算成百分比后再次取整。"""
    first = policy.own.project(old['gaps'], cap)
    ranking = policy.contextual(first[0])
    score = priority_map(ranking)
    original = ranking.layout(ranking.project(old['gaps'], cap))
    chunks = (features(policy.data, original, score, slice(i, i+48)) for i in range(0, len(score), 48))
    delta = torch.cat([residual(x.to(device)).cpu() for x in chunks])
    base = layout(original, score, delta)
    a, b = old['gaps']
    bids = torch.stack((score, score+delta[..., 0]-a, score+delta[..., 1]-a-b), -1)
    return base, bids


def verify_parent(args, old, records, identity):
    saved = load(args.previous/'model.pt')
    prior = read(args.previous/'plan.json')
    if (saved['plan'] != prior or prior['version'] != 'priority_residual_panels_v2'
            or prior['identity'] != identity or prior['scenes'] != list(TRAIN)
            or prior['fraction'] != .8 or prior['snr_db'] != 10. or prior['split'] != 'validation'
            or prior['priority_sha256'] != digest(args.old_budget)
            or prior['priority_sha256'] != old['policy_sha256']
            or prior['radius'] != .24*old['gaps'][1]
            or any(old['ply_sha256'][s] != r['ply_sha256'] for s, r in records.items())):
        raise ValueError('v2 评分器、预算或编解码器身份不匹配')
    net = PriorityResidual(saved['input_dim'], prior['radius'])
    net.load_state_dict(saved['state'])
    return prior, net.to(args.device).eval().requires_grad_(False)


def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    args.phase = 'fit'
    model, attr, records, config, objective, identity = codec(args, TRAIN)
    old = read(args.center_run/'plan.json')
    prior, residual = verify_parent(args, old, records, identity)
    ck = load(args.old_budget)
    if list(ck['gaps']) != old['gaps']:
        raise ValueError('增量门槛不一致')
    frozen = ContextKeep()
    frozen.load_state_dict(ck['policy'])
    frozen.to(args.device).eval().requires_grad_(False)
    plan = dict(version='global_reentry_v3', parent=digest(args.previous/'model.pt'), identity=identity,
                ply={s: r['ply_sha256'] for s, r in records.items()}, priority=old['policy_sha256'],
                seed=prior['seed'], gaps=old['gaps'], radius=prior['radius'], train_batch=prior['train_batch'],
                scenes=list(TRAIN), fraction=.8, snr_db=10., split='validation', views=96, draws=12,
                shadow_draws=3, trials=3, epochs=20)
    start(args, plan)
    current = read(args.previous/'complete.json')['results']
    scenes = {}
    for index, scene in enumerate(sources(args.manifest, args.root, records)):
        path = args.out/scene.name
        path.mkdir(exist_ok=True)
        policy, ref, _ = make_policy(scene, attr, frozen, config, old)
        base, bids = anchor(policy, old, ref, residual, args.device)
        q = original_order(scene, base)
        origin = args.previous/scene.name/'adjusted'
        fields = AllocationUses(scene, q, 3).fields
        specs = specs_for(scene, 'validation', config, plan['trials'])
        baseline = archived_e(origin, q, fields, specs, ref)
        if (any(current[scene.name]['corrected'][k] != v for k, v in baseline.items())
                or sum(fields.values()) > ref*80//100):
            raise ValueError('基准名单、验证视角或分项开销未复现 v2')
        print(scene.name, 'verified v2', baseline['uses'], 'cap', ref*80//100, flush=True)
        snapshot = path/'feedback.pt'
        check = dict(base=tier_hash(base), plan=plan, name=scene.name)
        if not snapshot.exists():
            feedback = collect(scene, attr, model, config, objective, base, policy.data.valid, bids, fields,
                               path, plan['seed']+index, plan['train_batch'], args.memory_fraction)
            save(snapshot, dict(check=check, feedback=feedback))
            print(scene.name, 'feedback saved', flush=True)
            del feedback
        if not args.collect_only:
            sample = load(snapshot)
            if sample['check'] != check:
                raise ValueError('采集结果和本轮训练条件不一致')
            scenes[scene.name] = scene, policy.data, base, bids, ref, baseline, sample['feedback']
        del policy
    if args.collect_only:
        print('collection complete', flush=True)
        return
    from .priority_reallocation_fit import train_and_compare
    train_and_compare(args, model, attr, config, objective, plan, scenes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'center-run', 'gain-checkpoint', 'previous', 'old-budget'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--memory-fraction', type=float, default=.6)
    parser.add_argument('--collect-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
