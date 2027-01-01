"""把 G2 后训的三段保护接入分配、换档采样和整场渲染。"""
from dataclasses import dataclass

import torch

from .displacement_evaluation import restore_context
from .online_geometry_training import digest, load, read
from .priority_large_experiment import setup
from .progressive_power import ENDS, transform
from .progressive_power_cache import base_state, frozen_prefix


@dataclass(frozen=True)
class PacketProtection:
    bank: tuple
    chunk: int

    def __call__(self, x, tiers, counts, variance):
        depth = ENDS.index(x.shape[-1])
        if not 1 <= depth <= len(self.bank) or int(tiers.max()) != depth:
            raise ValueError('保护档数与实发前缀不符')
        return transform(x, tiers, counts, self.bank[:depth], variance, self.chunk)


def endpoint(args, *, active=None):
    """原分配器的身份只用于还原几何和排序先验，属性路径由 G2 独立校验。"""
    archive = read(args.prior_run/'plan.json')
    inactive = {k: v for k, v in archive['ply'].items() if active is not None and k not in active}
    parent, records, components, prior = setup(args, persist=False, inactive_ply=inactive)
    geo, _, config, objective, old, frozen, residual = components
    path = args.prior_run/'selected.pt'
    snapshot = load(path)
    if (snapshot['plan'] != parent or archive != parent
            or not 1 <= snapshot['selected'] <= len(parent['schedule'])):
        raise ValueError('八场景排序先验与原训练计划不符')
    selected = args.prior_run/f"round_{snapshot['selected']:02d}"/'model.pt'
    checkpoint = load(selected)
    if (checkpoint['plan'] != parent or checkpoint['state'].keys() != snapshot['state'].keys()
            or any(not torch.equal(val, checkpoint['state'][key]) for key, val in snapshot['state'].items())):
        raise ValueError('先验权重与选中轮次不一致')
    prior.load_state_dict(snapshot['state'])
    prior.eval().requires_grad_(False)
    run = args.protected_run
    state, hashes = base_state(run/'base', 3)
    bank, ids = frozen_prefix(run, hashes, 3, args.device, coordinated=True, partial=True, anchored=False)
    # 只读身份和计算参数，分配器不读取旧 B80 的分档表、画质或留出标签。
    proof = read(run/'q3'/'eval'/'truck'/'b80'/'plan.json')
    if (proof['base'] != hashes or proof['prefix'] != ids or proof['stage'] != 3
            or proof['checkpoint_step'] != state['progress']['step']
            or proof['geometry'] != parent['identity'] or proof['snr_db'] != parent['snr_db']
            or proof['ply'] != parent['ply']['truck'] or proof['point_alpha'] != .5
            or not all(load(run/f'q{k}'/'train'/'final.pt')['plan'].get('efficiency') for k in (2, 3))):
        raise ValueError('三档方向保护与双分支 G2、坐标或块增益的来源不一致')
    if active is not None:
        records = {name: records[name] for name in active}
    attr = restore_context(state, records, torch.device(args.device), through=3)
    attr.allocation_protection = PacketProtection(tuple(bank), proof['chunk'])
    identity = dict(base=hashes, prefix=ids, step=proof['checkpoint_step'], point_alpha=proof['point_alpha'],
                    prior=digest(path), selected=snapshot['selected'], chunk=proof['chunk'])
    return parent, records, (geo, attr, config, objective, old, frozen, residual), prior, identity
