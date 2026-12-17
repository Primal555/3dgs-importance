from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import region_mix_experiment as experiment
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_curve_experiment import make_policy
from gaussian_jscc.context_joint_experiment import deliver
from gaussian_jscc.context_keep import ContextKeep, original_order
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.region_mix import RegionValue, alternatives, fit, group_ids, select, verify
from gaussian_jscc.sibling_geometry import BLOCK
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


def fixture():
    base = torch.zeros(5, BLOCK, dtype=torch.long)
    base[0, :11] = torch.tensor([1, 1, 1, 3, 3, 3, 2, 2, 2, 2, 2])
    base[1] = 2
    base[2, :7] = torch.tensor([1, 1, 1, 1, 1, 3, 3])
    base[4, :7] = torch.tensor([0, 2, 2, 2, 2, 2, 3])
    return base


def test_budget_per_block_ties_empty_tail_and_direction():
    base = fixture()
    plans = alternatives(base, torch.ones_like(base).float())
    _, flat, split = plans.unbind(1)
    assert flat[0, :11].tolist() == [2, 2, 2, 3, 2, 2, 2, 2, 2, 2, 2]
    assert split[0, :11].tolist() == [1, 1, 1, 3, 3, 3, 3, 3, 1, 1, 1]
    assert torch.equal(flat[1:], base[1:])
    assert torch.equal(split[1:4], base[1:4])
    assert split[4, :7].tolist() == [0, 3, 3, 1, 1, 1, 3]
    for candidate in (flat, split):
        verify(base, candidate)
        ids = group_ids(base, candidate)
        assert ids.shape == (2*int((base > 0).sum()),)
        assert torch.equal(*ids.chunk(2))
        assert set(ids.unique().tolist()) == ({-1, 0} if candidate is flat else {-1, 0, 4})
    for i, tier in ((0, 0), (0, 3)):
        bad = flat.clone()
        bad[0, i] = tier
        with pytest.raises(ValueError):
            verify(base, bad)
    bad = base.clone()
    bad[1, :5] = torch.tensor([1, 1, 1, 3, 3])
    with pytest.raises(ValueError):
        verify(base, bad)


def test_network_can_keep_or_choose_distinct_directions():
    torch.set_num_threads(1)
    base = fixture()
    plans = alternatives(base, torch.arange(BLOCK).float().expand_as(base))
    model = RegionValue(1)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    features = torch.tensor([[1., -1.], [1., 1.], [-1., -1.], [1., 1.], [-1., 1.]])[..., None]
    assert torch.equal(select(plans, features, model.state_dict())[0], base)
    x = torch.linspace(-1., 1., 1024)[:, None]
    state = fit(x, x[:, 0], 17)
    result, decisions = select(plans, features, state)
    assert decisions.tolist() == [1, 0, 0, 0, 2]
    verify(base, result)


@torch.no_grad()
def test_true_jscc_ledger_and_clean_branch():
    torch.set_num_threads(1)
    torch.manual_seed(12)
    scene, endpoints = build()
    scene.order = np.arange(len(scene.raw))
    attr = endpoints['native']
    net = ContextKeep().eval().requires_grad_(False)
    policy, ref, _ = make_policy(scene, attr, net, SimpleNamespace(attribute_batch=2), dict(batch=2))
    plans, x, fields = experiment.propose(scene, policy, ref, [.84, .76], 80)
    assert torch.equal(plans[:, 0], policy.allocate([.84, .76], ref*80//100))
    assert x.shape[:2] == (scene.blocks, 2) and torch.isfinite(x).all()
    assert (plans[:, 0:1] != plans[:, 1:]).any()
    model = OnlineGeometry().eval().requires_grad_(False)
    model.vector = VectorDisplacement(model).eval()
    clean = []
    for candidate in plans.unbind(1):
        assert AllocationUses(scene, original_order(scene, candidate), 3).fields == fields
        _, direct = deliver(model, attr, scene, candidate, 373, 2, clean=True)
        clean.append(direct)
    for other in clean[1:]:
        torch.testing.assert_close(clean[0], other)


def test_training_only_pairs_and_restart(tmp_path, monkeypatch):
    scene = SimpleNamespace(name='truck', record=dict(train_view_names=list('abcdef'),
                            validation_view_names=['g'], test_view_names=['h']))
    scene.views = lambda selected: ({n: n for n in selected}, None)
    base = fixture()
    plans = alternatives(base, torch.zeros_like(base).float())
    features = torch.ones(len(base), 2, 4)
    calls = []
    def emit(_, attr, scene, layout, draw, batch, clean):
        calls.append(draw)
        assert not clean
        return torch.full((int((layout > 0).sum()),), draw), None
    def label(a, b, ids, size, cameras, ref, objective, clean):
        assert torch.equal(a, b) and not clean and len(cameras) == 2
        assert set(cameras) <= set('abcdef')
        return torch.bincount(ids[ids >= 0], minlength=size).double()
    monkeypatch.setattr(experiment, 'deliver', emit)
    monkeypatch.setattr(experiment, 'directional', label)
    args = SimpleNamespace(out=tmp_path, seed=3, draws=3, views=2, pause_after_first=True)
    inputs = (args, None, None, scene, SimpleNamespace(attribute_batch=2), None, 80,
              plans, features, {'gain': 18})
    assert experiment.examples(*inputs) is None
    assert len(calls) == 3
    args.pause_after_first = False
    x, y = experiment.examples(*inputs)
    assert len(calls) == 9 and len(set(calls)) == 3 and len(y) == len(x) == 3
    assert (y < 0).all()
    with pytest.raises(ValueError):
        experiment.examples(*inputs[:-1], {'gain': 24})
    scene.record['test_view_names'] = ['b']
    with pytest.raises(ValueError):
        experiment.training_draws(scene, 0, 3, 3, 2)


def test_transfer_uses_frozen_policy_and_exact_block_cost(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    train = tmp_path/'fit'
    train.mkdir()
    scene = SimpleNamespace(name='drjohnson', raw=torch.zeros(5*BLOCK, 59),
                            order=np.arange(5*BLOCK)[::-1].copy())
    plan = dict.fromkeys(('endpoint', 'coordinate_sha256', 'snapshot_sha256', 'policy_sha256',
                         'snr_db', 'batch', 'gaps', 'cost', 'objective', 'reference', 'gain_sha256',
                         'gain_mode', 'center_sha256'), 'fixed')
    plan.update(ply_sha256={'drjohnson': 'heldout'}, trials=3)
    trained = dict(plan, version=experiment.VERSION, training_scenes=list(experiment.TRAIN),
                   ply_sha256=dict(truck='a', playroom='b'))
    policy = train/'region.pt'
    torch.save(dict(plan=trained, state=RegionValue(1).state_dict()), policy)
    experiment.write(train/'plan.json', trained)
    experiment.write(train/'complete.json', dict(sha256=experiment.digest(policy)))
    archive = tmp_path/'reference/transfer'
    folder = archive/scene.name/'b80/frozen'
    folder.mkdir(parents=True)
    experiment.write(archive/'plan.json', dict(plan, split='test'))
    base = fixture()
    plans = alternatives(base, torch.ones_like(base).float())
    q = original_order(scene, base)
    fields = AllocationUses(scene, q, 3).fields
    np.save(folder/'tiers.npy', q.numpy())
    monkeypatch.setattr(experiment, 'sources', lambda *a, **kw: [scene])
    monkeypatch.setattr(experiment, 'make_policy', lambda *a: (SimpleNamespace(data=None), 50000, None))
    monkeypatch.setattr(experiment, 'propose', lambda *a: (plans, torch.randn(5, 2, 1), fields))
    monkeypatch.setattr(experiment, 'reference_views', lambda *a, **kw: None)
    def specs(s, split, cfg, trials):
        assert split == 'test' and trials == 3
        return [1, 2, 3]
    monkeypatch.setattr(experiment, 'specs_for', specs)
    def measure(path, model, attr, source, layout, cap, *a):
        assert cap == sum(fields.values())
        assert AllocationUses(source, original_order(source, layout), 3).fields == fields
        return dict(source_psnr=30., photo_psnr=25., distortion=.01, uses=cap, clean_photo_psnr=28.)
    monkeypatch.setattr(experiment, 'measure_point', measure)
    args = SimpleNamespace(phase='transfer', out=tmp_path/'out', policy=policy, reference=archive.parent,
                           trials=3, resume=False, manifest=Path('unused'), root=tmp_path)
    attr = SimpleNamespace(attr_mean=torch.zeros(1))
    experiment.evaluate(args, None, attr, None, {}, None, None, plan)
    report = json.loads((args.out/'complete.json').read_text())['results']['drjohnson']
    assert set(report['points']) == {'base', 'toward_q2', 'toward_q13', 'adaptive'}
    assert sum(report['decisions'].values()) == len(base)
