from itertools import permutations

import numpy as np
import pytest
import torch

from gaussian_jscc.value_cross_experiment import assign, crossed, old_sort


def test_cross_holds_block_counts_and_crosses_lists():
    # 第二块有填充，末块全删。即使填充评分很高也必须排除。
    old = torch.tensor([[3, 0, 1, 2], [0, 2, 1, 0], [0, 0, 0, 0]])
    valid = torch.ones_like(old, dtype=torch.bool)
    valid[1, 3] = False
    order = np.array([0, 5, 3, 2, 6, 4, 1, 8, 9, 10, 11])
    values = torch.tensor([[[0., 0., 0.], [0., 0., 8.], [0., 4., 6.], [7., 5., 1.]],
                           [[0., 6., 0.], [1., 0., 0.], [2., 0., 0.], [99., 99., 99.]],
                           [[1., 1., 1.]]*4])
    x = crossed(old, order, valid, values)
    assert torch.equal(x['A'], old)
    assert x['B'].tolist() == [[0, 1, 2, 3], [1, 0, 2, 0], [0, 0, 0, 0]]
    assert x['C'].tolist() == [[2, 0, 3, 1], [0, 2, 1, 0], [0, 0, 0, 0]]
    assert x['D'].tolist() == [[0, 3, 2, 1], [2, 0, 1, 0], [0, 0, 0, 0]]
    with pytest.raises(ValueError):
        old_sort(order, valid, old)
    with pytest.raises(ValueError):
        crossed(old, order[::-1].copy(), valid, values)


@pytest.mark.parametrize('fixed', [True, False])
def test_fixed_quota_is_optimal_under_signed_gains(fixed):
    rng = torch.Generator().manual_seed(911)
    old = torch.tensor([[1, 2, 0, 3, 0], [1, 1, 3, 0, 1], [0]*5, [2]*5])
    valid = old > 0 if fixed else torch.ones_like(old, dtype=torch.bool)
    for _ in range(5):
        scores = torch.randn(4, 5, 3, generator=rng)
        got = assign(scores, old, valid)
        for i, row in enumerate(old.tolist()):
            candidates = torch.tensor(list(set(permutations(row))))
            candidates = candidates[~candidates[:, ~valid[i]].any(1)]
            table = torch.nn.functional.pad(scores[i], (1, 0))
            best = table[torch.arange(5), candidates].sum(1).max()
            torch.testing.assert_close(table[torch.arange(5), got[i]].sum(), best)
    with pytest.raises(ValueError):
        assign(scores, old, torch.zeros_like(valid))
