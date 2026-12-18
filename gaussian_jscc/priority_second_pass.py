"""固定共享排序和 v3 权重，首轮硬分档后只更新一次发送端上下文。"""
import argparse
from pathlib import Path
import time

import torch

from .context_allocation_cost import AllocationUses
from .context_curve_experiment import make_policy, specs_for, start
from .context_keep import ContextKeep, original_order
from .displacement_evaluation import reference_views
from .displacement_experiment import base_args
from .online_geometry_scene import sources
from .online_geometry_training import digest, load, read, write
from .priority_reallocation import AllocationDelta, allocate, sender_inputs
from .priority_reallocation_experiment import anchor
from .priority_reallocation_fit import changes, compare
from .priority_residual import PriorityResidual
from .value_experiment import TRAIN, assess, codec


@torch.no_grad()
def two_passes(net, data, base, bids, cap, gaps, device, *, training=False):
    """两次都相对同一套分数重新报价，第一遍只提供布局，不累加上一遍的修正。"""
    context = base
    outputs = {}
    for key in ('first', 'second'):
        t = time.monotonic()
        x = sender_inputs(data, context, device)
        result = allocate(net, x, bids, data.valid, context, cap, gaps, joint_only=True)
        q, uses = result['joint']
        outputs[key] = q, uses, time.monotonic()-t
        context = q
    # 渲染最终名单，监督作出该决策时看到的特征。再次提取会引入第三遍上下文。
    if training:
        return outputs, x, result['adjusted']
    return outputs


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    args.phase = 'fit'
    model, attr, records, config, obj, identity = codec(args, TRAIN)
    old = read(args.center_run/'plan.json')
    ck, v2, v3 = [load(p) for p in (args.old_budget, args.v2, args.v3)]
    trained = v3['plan']
    if (v2['plan']['version'] != 'priority_residual_panels_v2'
            or trained['version'] != 'global_reentry_v3' or trained['parent'] != digest(args.v2)
            or any(p['identity'] != identity for p in (trained, v2['plan']))
            or trained['priority'] != digest(args.old_budget) or trained['priority'] != old['policy_sha256']
            or list(ck['gaps']) != old['gaps'] or trained['gaps'] != old['gaps']
            or trained['ply'] != {s: r['ply_sha256'] for s, r in records.items()}
            or trained['fraction'] != .8 or trained['snr_db'] != 10. or trained['split'] != 'validation'
            or trained['scenes'] != list(TRAIN) or trained['trials'] != 3):
        raise ValueError('链路、分配器与 v3 训练条件不符')
    frozen, residual, net = (ContextKeep(), PriorityResidual(v2['input_dim'], v2['plan']['radius']),
                             AllocationDelta(v3['input_dim'], trained['radius']))
    for module, state in ((frozen, ck['policy']), (residual, v2['state']), (net, v3['state'])):
        module.load_state_dict(state)
        module.to(args.device).eval().requires_grad_(False)
    start(args, dict(v3=digest(args.v3), parent=trained, passes=2, update='refresh sender_inputs only'))
    results = {}
    for scene in sources(args.manifest, args.root, records):
        folder = args.out/scene.name
        policy, ref, _ = make_policy(scene, attr, frozen, config, old)
        base, bids = anchor(policy, old, ref, residual, args.device)
        cap = ref*80//100
        layouts = two_passes(net, policy.data, base, bids, cap, old['gaps'], args.device)
        specs = specs_for(scene, 'validation', config, 3)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=obj, only_spec=True)
        record = results[scene.name] = {}
        for key, (q, uses, elapsed) in layouts.items():
            fields = AllocationUses(scene, original_order(scene, q), 3).fields
            if sum(fields.values()) != uses or not 0 < uses <= cap:
                raise ValueError('整包账本或预算不符')
            movement = changes(base if key == 'first' else layouts['first'][0], q, policy.data.valid)
            print(scene.name, key, 'cap', cap, 'spent', uses, 'sec', round(elapsed, 3), movement, flush=True)
            point = assess(folder/key, model, attr, scene, q, specs, config, obj, measure, cap, ref)
            if point['uses'] != uses or any(read(folder/key/f'{i}.json')['fields'] != fields for i in range(3)):
                raise ValueError('实际收发与分配器成本不符')
            record[key] = dict(point=point, movement=movement, seconds=elapsed)
            if key == 'second':
                record['difference'] = compare(record['first']['point'], point, folder/'first', folder/'second')
                print(scene.name, 'second minus first', record['difference'], flush=True)
            write(args.out/'progress.json', results)
        del measure, policy
    write(args.out/'complete.json', dict(results=results))
    print('second pass complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'center-run', 'gain-checkpoint', 'v2', 'v3', 'old-budget'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--memory-fraction', type=float, default=.65)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
