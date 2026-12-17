"""同一保留名单下的正档位收益与整包成本。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_tier_value import differences, layouts
from gaussian_jscc.sibling_geometry import BLOCK


def sample():
    n = 2*BLOCK+9
    scene = SimpleNamespace(raw=torch.empty(n, 0), order=np.random.default_rng(16).permutation(n))
    q = torch.zeros(n, dtype=torch.long)
    priority = scene.order[[2, 5, 1, 0, 7, 2*BLOCK+2]]
    q[priority] = 3
    q[scene.order[10:15]] = 1
    q[scene.order[BLOCK+2:BLOCK+7]] = 2
    return scene, q, priority


def test_donors_kept_even_if_last_block_ranks_low():
    scene, q, ranking = sample()
    result, meta = layouts(scene, q, ranking)
    assert meta['coverage_swaps'] == 1 and meta['unspent_vs_b80'] == 16
    assert meta['q3_blocks'] == 2
    assert (result['q2'] == 2).all() and torch.equal(result['b80'], q)
    assert torch.equal(result['keep_q2'], 2*(q > 0).long())
    dual = result['keep_q23']
    assert torch.equal(dual > 0, q > 0)
    assert torch.equal(dual[ranking], torch.tensor([3, 2, 2, 2, 2, 3]))
    fields = AllocationUses(scene, q, 3).fields
    costs = AllocationUses(scene, dual, 3).fields
    assert costs == dict(fields, attributes=fields['attributes']-16)
    assert (dual != 1).all()


def test_wrong_ranking_and_insufficient_budget_rejected():
    scene, q, ranking = sample()
    for ids in [ranking[1:], np.repeat(ranking[:1], len(ranking)), ranking.astype(float)]:
        with pytest.raises(ValueError):
            layouts(scene, q, ids)
    q[scene.order[15:19]] = 1
    with pytest.raises(ValueError):
        layouts(scene, q, ranking)


def test_deltas_cover_the_full_change_including_cost():
    def row(x):
        return dict(measured_uses=x, received=dict(source_psnr=x, photo_psnr=2*x,
                                                  source_mse=x/100, structure_error=x/20))
    rows = {k: [row(x), row(x+shift)] for k, x, shift in
            [('q2', 10, 0), ('keep_q2', 6, 0), ('keep_q23', 8, 2), ('b80', 9, 1)]}
    delta = differences(rows)
    assert delta['b80_minus_keep_q23']['photo_psnr'] == dict(mean=1., draws=[2, 0])
    assert delta['b80_minus_keep_q23']['uses'] == 1
    assert delta['b80_minus_q2']['source_psnr']['mean'] == -.5
