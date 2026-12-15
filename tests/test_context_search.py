"""成组换档的成本守恒、遮罩梯度及各阶段隔离。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import context_search_experiment as experiment
from gaussian_jscc.context_search import (POSITIVE, REENTRY, combine, fields, group_index,
                                          proposals, verify)
from gaussian_jscc.context_keep import blocks
from gaussian_jscc.online_geometry_scene import BLOCK
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion


def fixture():
    n = 33*BLOCK+7
    scene = SimpleNamespace(raw=torch.empty(n, 0), order=np.random.default_rng(36).permutation(n))
    valid = blocks(torch.ones(n, dtype=torch.bool))
    q = torch.zeros_like(valid, dtype=torch.long)
    for row in range(len(q)-1):
        k = 165+(row % 2)
        q[row, :k] = torch.arange(k)%3+1
    q[2] = 0
    q[5] = 3
    q[-1, :7] = 1
    score = torch.randn(q.shape, generator=torch.Generator().manual_seed(66))
    return scene, valid, q, score


@pytest.mark.parametrize('family', POSITIVE+REENTRY)
def test_paired_moves_preserve_exact_budget_for_arbitrary_subsets(family):
    torch.set_num_threads(1)
    scene, valid, q, score = fixture()
    original = fields(scene, q)
    moves = proposals(q, valid, score, family, 126)
    assert moves.size > 2 and not torch.equal(q, moves.proposed)
    assert torch.equal(proposals(q, valid, score, family, 126).proposed, moves.proposed)
    assert len(group_index(q, moves)) == (q > 0).sum()
    if family in REENTRY:
        assert not torch.equal(q > 0, moves.proposed > 0)
    for k in range(moves.size):
        take = torch.arange(moves.size) == k
        candidate = moves.select(q, take)
        assert not candidate[~valid].any()
        verify(scene, q, candidate, family)
        if family == 'population':
            assert abs(int((candidate > 0).sum()-(q > 0).sum())) == 2
            assert abs(fields(scene, candidate)['attributes']-original['attributes']) == 24
        else:
            assert fields(scene, candidate) == original
    delta = torch.ones(2, moves.size)
    delta[0, ::2] = -2.
    winner, take = combine(q, moves, delta)
    assert take.tolist() == [(i % 2 == 0) for i in range(moves.size)]
    verify(scene, q, winner, family)
    delta[0, 0] = torch.nan
    with pytest.raises(ValueError):
        combine(q, moves, delta)


def test_no_moves_and_invalid_masks():
    scene, valid, q, score = fixture()
    moves = proposals(q*0+valid.long(), valid, score, 'population', 2)
    assert moves.size == 0
    assert torch.equal(moves.select(q, torch.zeros(0, dtype=torch.bool)), q)
    with pytest.raises(ValueError):
        proposals(q+1, valid, score, 'return', 2)
    with pytest.raises(ValueError):
        verify(scene, q, q*0, 'within')


def test_train_camera_noise_isolation():
    record = dict(train_view_names=list('abcdefghijkl'), validation_view_names=['v'], test_view_names=['t'])
    scene = SimpleNamespace(record=record, name='truck', blocks=8)
    args = SimpleNamespace(seed=72, probe_views=4, views=8, draws=2)
    probe, draws, specs = experiment.training(scene, args)
    assert not set(probe).intersection(specs[0].views)
    assert set(probe).union(specs[1].views) == set(record['train_view_names'])
    assert len(set(draws+[s.draw for s in specs])) == 4
    record['test_view_names'] = ['b']
    with pytest.raises(ValueError):
        experiment.training(scene, args)


@torch.no_grad()
def test_two_endpoint_gradient_and_group_index(monkeypatch):
    # 线性渲染的平方误差沿掩码插值是二次函数。端点平均导数等于精确损失变化。
    monkeypatch.setattr(experiment, 'render',
                        lambda raw, *args, existence: (raw*existence[:, None]).sum(0))
    ref = SimpleNamespace(degree=3, white_background=False, get=lambda *a: torch.tensor([1., 1.]))
    a = torch.tensor([[3., 1.], [1., 2.]])
    b = torch.tensor([[1., 0.], [0., 1.], [1., 4.]])
    groups = torch.tensor([0, 1, 0, 0, 1])
    obj = CleanPhotoDistortion('mse', 0., 1.)
    out = experiment.directional(a, b, groups, 2, [None], ref, obj, clean=False)
    assert out[0] < 0 < out[1]
    expected = (b.sum(0)-1).square().mean()-(a.sum(0)-1).square().mean()
    assert float(out.sum()) == pytest.approx(float(expected))


@torch.no_grad()
def test_search_replays_baseline_and_resumes_with_actual_packets(tmp_path, monkeypatch):
    from gaussian_jscc.context_curve_experiment import curve_scene, make_policy
    from gaussian_jscc.context_keep import ContextKeep
    from gaussian_jscc.online_geometry import OnlineGeometry
    from gaussian_jscc.vector_displacement import VectorDisplacement
    from test_cooperative_link import build

    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.name, scene.order = 'truck', np.arange(len(scene.raw))
    scene.record = dict(train_view_names=['p', 'c'], validation_view_names=['v'], test_view_names=['t'])
    ref = SimpleNamespace(degree=3, white_background=False, get=lambda *a: torch.ones(2))
    scene.views = lambda selected: ({n: n for n in selected}, ref)
    monkeypatch.setattr(experiment, 'render',
                        lambda raw, *args, existence: (raw[:, :2]*existence[:, None]).mean(0))
    monkeypatch.setattr(experiment, 'photo', lambda *a: torch.ones(2))
    def compare(scene, spec, *args, **kwargs):
        def measure(raw):
            value = float(raw[:, 0].square().mean())
            return dict(source_psnr=25., photo_psnr=24., source_photo_psnr=26., source_mse=value,
                        structure_error=.04, photo_mse=value, views=[dict(name=k) for k in spec.views])
        return measure
    monkeypatch.setattr(experiment, 'reference_views', compare)
    monkeypatch.setattr('gaussian_jscc.context_curve_experiment.reference_views', compare)
    attr, net = endpoints['native'].eval(), ContextKeep().eval()
    model = OnlineGeometry().eval().requires_grad_(False)
    model.vector = VectorDisplacement(model).eval()
    objective = CleanPhotoDistortion('mse', 0., 1.)
    cfg = SimpleNamespace(seed=42, validation_views=1, attribute_batch=2)
    args = SimpleNamespace(curve=tmp_path/'curve', seed=5, probe_views=1, views=1, trials=1, draws=2,
                           split='validation', percent=[80], radius=.2, rounds=1)
    args.out = args.curve
    plan = dict(batch=3, gaps=[.84, .76])
    base = curve_scene(args, scene, model, attr, net, cfg, objective, plan)
    args.out = tmp_path/'search'
    policy, cost, _ = make_policy(scene, attr, net, cfg, plan)
    inputs = (args, scene, policy, cost, 80, model, attr, cfg, objective, plan)
    result = experiment.optimize(*inputs)
    assert result['frozen'] == base['points']['b80']
    assert result['A']['uses'] == result['B']['uses'] == result['C']['uses']
    assert result == experiment.optimize(*inputs)
