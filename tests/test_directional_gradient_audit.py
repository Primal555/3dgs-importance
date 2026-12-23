import copy

import pytest
import torch

from gaussian_jscc.directional_gradient_audit import RATIOS, branches, cadence


def fixture():
    layer = torch.nn.Linear(3, 2).double()
    other = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    params = [*layer.parameters(), other]
    adam = torch.optim.Adam(params, lr=1e-3)
    for step in (1, 2, 3):
        for p in params:
            p.grad = torch.full_like(p, -step/10)
        adam.step()
    for p in params:
        p.grad = torch.ones_like(p)
    return layer, other, adam


def test_independent_adam_candidates_have_the_requested_strength():
    layer, other, adam = fixture()
    history = copy.deepcopy(adam.state_dict())
    initial = copy.deepcopy(layer.state_dict())
    before = other.detach().clone()
    aux = [torch.full_like(p, -1e-12) for p in layer.parameters()]
    cosine, candidates = branches(layer, adam, aux, 24.)
    assert cosine == pytest.approx(-1.)
    assert [row['ratio'] for row, _ in candidates] == list(RATIOS)
    assert candidates[0][0]['relative_change'] == 0.
    for (row, state), ratio in zip(candidates, RATIOS, strict=True):
        expected = copy.deepcopy(layer)
        expected.load_state_dict(initial)
        untouched = torch.nn.Parameter(before.clone())
        reference = torch.optim.Adam([*expected.parameters(), untouched])
        reference.load_state_dict(copy.deepcopy(history))
        for p in expected.parameters():
            p.grad = torch.full_like(p, 1.-ratio)
        untouched.grad = torch.ones_like(untouched)
        reference.step()
        assert row['measured'] == pytest.approx(ratio, abs=1e-13)
        torch.testing.assert_close(other, untouched, rtol=0., atol=0.)
        for k, v in expected.state_dict().items():
            torch.testing.assert_close(state[k], v, rtol=0., atol=1e-14)
    assert all(int(s['step']) == 4 for s in adam.state.values())


def test_reject_global_clipping_that_confounds_other_parameters():
    layer, _, adam = fixture()
    with pytest.raises(ValueError, match='全局裁剪'):
        branches(layer, adam, [torch.ones_like(p) for p in layer.parameters()], 1.)


def test_reject_missing_supervision():
    layer, _, adam = fixture()
    with pytest.raises(ValueError, match='梯度异常'):
        branches(layer, adam, [torch.zeros_like(p) for p in layer.parameters()], 24.)


def test_replay_scene_stride_and_interleaved_awgn_schedule():
    pools = dict(truck=187, playroom=164, bonsai=223)
    stats = cadence(dict(
        settings=dict(seed=42, views_per_step=32),
        directional_protection=dict(stride_per_scene=8, views_per_probe=4),
        selected_scenes=[dict(name=s, role='train') for s in pools],
        scene_records={s: dict(train_view_names=list(range(n))) for s, n in pools.items()},
        schedule=[dict(stage=1, phase='bootstrap', steps=18000),
                  dict(stage=1, phase='render', steps=1122, uniform_awgn_steps=750, uniform_finite_steps=150)]))
    assert stats['awgn'] == 936
    assert stats['original'] == dict(updates=117, retention=24, longest_gap=21,
                                     distinct_views=dict(truck=106, playroom=94, bonsai=115))
    for stride, total in [(8, 319), (4, 474), (2, 557), (1, 573)]:
        candidate = stats['global_stride'][str(stride)]
        assert candidate['longest_gap'] == stride-1
        assert candidate['updates'] == 936//stride
        assert sum(candidate['distinct_views'].values()) == total
