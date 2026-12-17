"""可选的第二张卡从训练目录读取真实布局，反向处理本轮的换档任务。

主卡按原顺序消费相同的实测值，不等待远端上线。两端共享目录时只交换档位和失真记录。
"""
import time

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_keep import blocks, original_order
from .online_geometry_scene import sources
from .online_geometry_training import digest, read, write
from .sibling_geometry import BLOCK
from .value_execution import ProbeBatch
from .value_feedback import actions_for, differences, intervene


def publish(folder, row, selected):
    request = {k: row[k] for k in ('scene', 'layout_sha256', 'round', 'draws')}
    request.update(views=selected, plan=digest(folder.parents[1]/'plan.json'))
    write(folder/'request.json', request)
    return digest(folder/'request.json')


def collect(folder, ticket, number, family, ids, engine):
    path = folder/f'assist_{number}.json'
    if not path.is_file():
        return None
    result = read(path)
    row = result['record']
    actions = actions_for(family)
    if (result['ticket'] != ticket or row['family'] != family or row['ids'] != ids or
            row['draws'] != engine.draws or row['ply_rows'] != engine.scene.order[ids].tolist() or
            row['actions'] != list(map(list, actions))):
        return None
    costs = []
    for action in actions:
        alt = engine.q.clone()
        alt.view(-1)[ids] = torch.tensor(action)
        fields = AllocationUses(engine.scene, original_order(engine.scene, alt), 3).fields
        costs.append(sum(fields.values()))
    values = torch.tensor(row['components'], dtype=torch.float64)
    if (values.shape != (len(engine.draws), len(actions), 3) or not values.isfinite().all()
            or costs != row['costs'] or (family == 'region' and len(set(costs)) != 1)):
        raise ValueError('辅助卡的渲染记录或整包开销异常')
    return differences(actions, values, len(engine.scene.raw)), row


def assist(args, model, attr, records, config, identity, version):
    plan_path = args.out/'plan.json'
    plan = read(plan_path)
    if (plan['version'] != version or plan['identity'] != identity or not plan['assist']
            or plan['ply'] != {s: r['ply_sha256'] for s, r in records.items()}):
        raise ValueError('辅助卡须使用同一训练目录、模型及场景')
    scenes = {s.name: s for s in sources(args.manifest, args.root, records)}
    while not (args.out/'complete.json').exists():
        pending = [p.parent for p in (args.out/'rounds').glob('*/request.json')
                   if not (p.parent/'result.json').exists() and not (p.parent/'assisted.json').exists()]
        if not pending:
            time.sleep(2)
            continue
        folder = max(pending)
        ticket = digest(folder/'request.json')
        req = read(folder/'request.json')
        scene = scenes[req['scene']]
        original = torch.from_numpy(np.load(folder/'tiers.npy', allow_pickle=False)).long()
        if (tier_hash(original) != req['layout_sha256'] or req['plan'] != digest(plan_path)
                or not set(req['views']).issubset(scene.record['train_view_names'])):
            raise ValueError('辅助任务的布局、训练计划或视角不匹配')
        q = blocks(original[scene.order])
        lookup, ref = scene.views(selected=req['views'])
        engine = ProbeBatch(model, attr, scene, q, req['draws'], config.attribute_batch,
                            [lookup[k] for k in req['views']], ref, decode_batch=plan['decode_batch'])
        engine.measure(q, prime=True)
        jobs = folder/'jobs.json'
        while not jobs.exists() and not (folder/'result.json').exists():
            time.sleep(1)
        if jobs.exists() and not (folder/'result.json').exists():
            work = read(jobs)
            if work['ticket'] != ticket:
                raise ValueError('辅助任务已切换布局')
            for number, job in reversed(list(enumerate(work['queries']))):
                if (folder/f'local_{number}.json').exists() or (folder/'result.json').exists():
                    break
                family, ids = job
                if len({i//BLOCK for i in ids}) != 1 or any(i < 0 or i >= len(scene.raw) for i in ids):
                    raise ValueError('辅助任务涉及非法块')
                _, row = intervene(engine, ids, family)
                row.update(family=family)
                write(folder/f'assist_{number}.json', dict(ticket=ticket, record=row))
                print('completed', folder.name, number, family, flush=True)
        write(folder/'assisted.json', dict(ticket=ticket, **engine.stats))
        del engine, lookup, ref
