"""从最终名单构造嵌套前缀。只读取训练场景的逐点档位，所有索引以原 PLY 行号为准。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .attribute_context_layout import scene_layout


def describe(directory, specs):
    root = Path(directory).resolve()
    plan = json.loads((root/'plan.json').read_text())
    selected = json.loads((root/'progress.json').read_text())['selected']
    names = [s['name'] for s in specs if s['role'] == 'train']
    if (plan['version'] != 'priority_cross_increment_g2_v1' or names != plan['train']
            or set(names) & set(plan['heldout']) or plan['snr_db'] != 10
            or plan['budgets'] != [60,70,80,90,100]):
        raise ValueError('需要相同训练场景和五档预算的 10 dB 分配记录')
    layouts = {}
    for spec in specs:
        name = spec['name']
        if name not in names:
            continue
        with Path(spec['ply']).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != plan['ply'][name]:
                raise ValueError(f'{name} 原 PLY 与分配记录不同')
        layouts[name] = {}
        for b in plan['budgets']:
            path = root/f'round_{selected:02}'/'validation'/name/f'b{b}'/'second'
            digest = json.loads((path/'summary.json').read_text())['tier_sha256']
            layouts[name][str(b)] = dict(path=str(path/'tiers.npy'), sha256=digest)
    return dict(selected=selected, layouts=layouts, budgets=plan['budgets'],
                mixed='random, within-block shifted, frozen policy; clamp final tiers at each prefix',
                reference='same retained PLY for both passes; primary and feedback share AWGN slots')


def read_layout(scene, record):
    values = np.load(record['path'], allow_pickle=False)
    if (values.dtype != np.uint8 or values.shape != (len(scene.raw),) or values.max() > 3
            or hashlib.sha256(values.tobytes()).hexdigest() != record['sha256']):
        raise ValueError(f'{scene.name} 分配名单校验失败')
    q = torch.from_numpy(values)
    rows = [q[ids.clamp_min(0)].long().masked_fill(ids < 0, 0) for ids in scene.group_ids]
    if any(int(b.max()) != 3 for b in rows):
        raise ValueError('当前三档训练批次缺少最高档，请检查原始分批')
    return rows


def rotate_blocks(rows, ids, generator):
    """在有效行中循环移动完整档位序列，保留块内占比、连续区间和空块。"""
    out = []
    for q, index in zip(rows, ids, strict=True):
        valid = index >= 0
        count = valid.sum(1, keepdim=True).clamp_min(1)
        shift = (torch.rand((len(q), 1), generator=generator)*count).long()
        src = (torch.arange(q.size(1))[None]+shift) % count
        out.append(q.gather(1, src).masked_fill(~valid, 0))
    return out


class LayoutBank:
    def __init__(self, spec, scenes):
        self.budgets = spec['budgets']
        self.bank = {s.name: {b: read_layout(s, spec['layouts'][s.name][str(b)])
                              for b in self.budgets} for s in scenes}

    def draw(self, scene, seed, index, visit):
        # 同一档位的带噪和干净序列各自轮换；不同档位复用同一最终名单。
        turn, kind = divmod(visit, 3)
        kind = (kind+index) % 3
        if kind == 0:
            return scene_layout(scene, 3, seed), 'random', None
        b = self.budgets[(turn+index) % len(self.budgets)]
        q = self.bank[scene.name][b]
        if kind == 1:
            return rotate_blocks(q, scene.group_ids, torch.Generator().manual_seed(seed)), 'shift', b
        return q, 'policy', b


def prefixes(final, tier, upper):
    if not 1 <= tier <= 3 or (upper and not tier < upper <= 3):
        raise ValueError('前缀档位错误')
    main = [q.clamp_max(tier) for q in final]
    high = [q.clamp_max(upper) for q in final] if upper else None
    return main, high


@torch.no_grad()
def paired_validation(model, scenes, caches, bank, plan, args, out):
    """两套冻结的信道在完全相同的名单、视角和噪声下验证。保持常规随机混档验收。"""
    from .modular_experiment import json_write
    from .progressive_attribute_evaluation import assess
    from .progressive_attribute_experiment import _same_q1_inputs
    old = torch.load(plan['nested_layouts']['reference']['path'], map_location='cpu', weights_only=True)
    if (not _same_q1_inputs(old['plan'], plan) or old['plan']['channel'] != plan['channel']
            or old['progress']['step'] != plan['total_updates'] or 'nested_layouts' in old['plan']):
        raise ValueError('固定布局对照需要同一底座和完整训练步数')
    final = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
    origin = model.identity()
    try:
        for label, state in [('shared', old['state']), ('nested', final)]:
            model.load_state_dict(state, strict=True)
            for scene in scenes:
                for budget in bank.budgets:
                    folder = out/'fixed_layout'/label/scene.name/f'b{budget}'
                    q = bank.bank[scene.name][budget]
                    json_write(folder/'layout.json', plan['nested_layouts']['layouts'][scene.name][str(budget)])
                    assess(model, scene, caches[scene.name]['batches'], args, folder, scope='validation',
                           layers=['mixed'], perceptual=None, fixed_layout=q)
    finally:
        model.load_state_dict(final, strict=True)
    if model.identity() != origin:
        raise RuntimeError('固定布局验收改变了权重')
