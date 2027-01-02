from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.budgeted_allocation_evaluation import tier_hash
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_curve_experiment import point_report
from gaussian_jscc.context_keep import blocks, original_order
from gaussian_jscc.online_geometry_training import write
from gaussian_jscc.priority_reallocation import project
from gaussian_jscc.raw_keep_exchange import archived, reopen


def fixture():
    n = 519
    scene = SimpleNamespace(raw=range(n), order=np.random.default_rng(42).permutation(n))
    valid = blocks(torch.ones(n, dtype=torch.bool))
    keep = valid.clone()
    keep[0, :4] = False
    keep[1:] = False
    return scene, valid, keep


def test_reopen_counts_geometry_tail_and_first_gain_in_new_blocks():
    scene, valid, keep = fixture()
    candidates = [256, 512, 0, 257, 513, 2, 1, 3]
    free = keep.clone()
    free.view(-1)[candidates] = True
    free[0, 15] = False  # 自由组另删的点依旧在固定集合中。
    score = torch.full(valid.shape, 100.)
    score.view(-1)[candidates] = torch.tensor([12., 11., 10., 9., 8., 7., 6., 6.])

    def cost(mask):
        return sum(AllocationUses(scene, original_order(scene, mask), 3).fields.values())

    masks = [keep.clone()]
    for i in candidates:
        masks.append(masks[-1].clone())
        masks[-1].view(-1)[i] = True
    changes = [cost(m)-cost(keep) for m in masks]
    for limit in [0, *changes]:
        idx = max(i for i, d in enumerate(changes) if d <= limit)
        mask, used = reopen(keep, free, score, limit)
        assert torch.equal(mask, masks[idx]) and used == changes[idx]
        cap = cost(keep)+2270
        layout, total = project(score[..., None].expand(-1, -1, 3), valid, cap, keep=mask)
        assert torch.equal(layout > 0, mask) and total == cost(layout) <= cap
    again, change = reopen(keep, keep, score, 1000)
    assert torch.equal(again, keep) and change == 0


def test_archived_verifies_ledger_ply_order_and_draw(tmp_path):
    scene, _, keep = fixture()
    original = original_order(scene, keep)
    np.save(tmp_path/'tiers.npy', original.numpy().astype(np.uint8))
    fields = AllocationUses(scene, original, 3).fields
    uses = sum(fields.values())
    ref = 2*uses
    spec = SimpleNamespace(draw=100, snr=10., views=('a', 'b'))
    received = dict(source_psnr=30., photo_psnr=22., source_photo_psnr=23.,
                    source_mse=.001, structure_error=.01, views=[dict(name=k) for k in spec.views])
    trial = dict(tier_sha256=tier_hash(original), fields=fields, measured_uses=uses, draw=spec.draw,
                 snr_db=10., clean=received, received=received, allocation_distortion=.01,
                 tiers=torch.bincount(original, minlength=4).tolist())
    write(tmp_path/'0.json', trial)
    write(tmp_path/'summary.json', dict(point_report([trial], ref), cap=ref*60//100))
    q, metrics = archived(scene, tmp_path, [spec], ref, 60)
    assert torch.equal(q, keep.long()) and metrics['uses'] == uses
    spec.draw += 1
    with pytest.raises(ValueError, match='交付'):
        archived(scene, tmp_path, [spec], ref, 60)
