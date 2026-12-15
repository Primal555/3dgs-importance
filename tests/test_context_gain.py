"""分层增益校准的收发一致性、缺档情况、实发账本与训练分割。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_curve_experiment import make_policy
from gaussian_jscc.context_gain import IDENTITY, MODES, GainNormalizer, configure, fit
from gaussian_jscc.context_gain_experiment import collect
from gaussian_jscc.context_keep import ContextKeep
from gaussian_jscc.online_geometry import OnlineGeometry
from test_cooperative_link import build


def test_normalization_prefixes_and_dead_columns():
    z = GainNormalizer(torch.tensor([1., 2., 3.]), torch.tensor([.3, .2, .1]))
    for n in (1, 2, 3):
        x = torch.rand(5, n)+.05
        assert torch.allclose(x, z.decode(z.encode(x)), atol=1.e-6)
    with pytest.raises(ValueError):
        GainNormalizer(torch.ones(3), torch.zeros(3))


def test_learned_gains_use_same_power_symbols_noise_and_allow_restore():
    torch.set_num_threads(1)
    torch.manual_seed(4)
    model = OnlineGeometry().eval().requires_grad_(False)
    scene, endpoints = build()
    m = torch.tensor([1.1, .8, .4])
    samples = (torch.randn(480, 3)*.2+m).exp2()
    plan = {k: k for k in IDENTITY}
    state, report = fit(model, list(samples[:320].T), list(samples[320:].T), plan, 2, 178)
    assert report['selected'] in MODES and state['step'] == 2
    assert torch.allclose(state['moments']['mean'], samples[:320].log2().mean(0), atol=1e-5)
    assert any(not torch.equal(v, state['learned'][k]) for k,v in state['original'].items())
    gains = samples[:4]
    counts = np.array([1,2,3,1])
    shared = dict(gain_counts=counts)
    old = model.common(scene.geom, gains, 10., 8211, **shared)
    for k in (*MODES, 'original'):
        configure(model, state, k, plan)
        _, rec, power, _, fields = model.common(scene.geom, gains, 10., 8211, **shared)
        assert power == pytest.approx(old[2], abs=1.e-6)
        assert torch.isfinite(rec).all() and (rec > 0).all()
        assert rec[0,1:].tolist() == [1.,1.]
        assert fields['gain'] == 6*sum(counts)
        if k == 'original':
            assert torch.equal(rec, old[1])
        table = model.gain_curve.dictionary()
        iq = model.gain_curve.encode(torch.rand(31), table)
        assert torch.allclose(iq.square().sum(1), torch.full((31,), 2.), atol=1.e-5)
        prefix = model.common(scene.geom, gains[:, :2], 10., 8211)
        assert prefix[1].shape == (4, 2) and prefix[-1]['gain'] == 48
    with pytest.raises(ValueError):
        configure(model, state, 'learned', dict(plan, endpoint='wrong'))


def test_only_transmitted_levels_enter_training_blocks():
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.arange(len(scene.raw))
    attr, cfg = endpoints['native'].eval(), SimpleNamespace(attribute_batch=2)
    policy, ref, _ = make_policy(scene, attr, ContextKeep().eval(), cfg, dict(batch=3))
    train, held = collect(scene, attr, policy, ref, cfg, dict(layouts=['q1','q2','q3']), 5)
    assert [len(v) for v in train] == [6,4,2]
    assert [len(v) for v in held] == [3,2,1]
    assert all((v > 0).all() for v in train+held)
