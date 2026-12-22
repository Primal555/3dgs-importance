from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import codeword_pairs as pairs
from gaussian_jscc.codeword_report import importance_comparison, matches, render_stats
from gaussian_jscc.codeword_separation import binary_error, error, signal_energy, trained_tier, THREE_FAMILY


def test_binary_awgn_and_full_prefix_energy():
    actual = binary_error(torch.tensor([0., .25, 1.]))
    torch.testing.assert_close(actual, torch.tensor([.5, .13177624, .01267366]))
    z = torch.zeros(2, 3, 6)
    y = z.clone()
    y[:, 0, 0] = 3
    y[:, 1, 5] = 4
    g = torch.zeros(2, 2, 4)
    h = g.clone()
    h[:, 1, 1] = 2.
    slot = torch.tensor([0, 1])
    a = signal_energy(z[..., :2], y[..., :2], slot, g[:, :1], h[:, :1])
    b = signal_energy(z, y, slot, g, h)
    assert torch.equal(torch.stack(b), torch.tensor([[9., 16.], [16., 9.], [12., 12.]]))
    assert (sum(a) == 9).all() and (sum(b) == 37).all()


def test_single_edit_preserves_xyz_and_other_points():
    raw = torch.arange(3*pairs.BLOCK*59).view(-1, 59).float()
    data = SimpleNamespace(raw=raw)
    p = dict(block=[0, 2], slot=[2, 5], donor=[0, 12])
    versions = dict(pairs.paired_blocks(data, p))
    base = versions.pop('original')
    for key, changed in versions.items():
        expected = torch.zeros_like(base, dtype=torch.bool)
        expected[[0, 1], p['slot'], pairs.FIELDS[key]] = True
        assert torch.equal(changed != base, expected)
        assert torch.equal(changed[expected], base[[0, 1], p['donor'], pairs.FIELDS[key]].flatten())


def test_equal_rotation_sign_and_tie():
    a, b = torch.zeros(2, 59), torch.zeros(2, 59)
    a[:, 7], b[:, 8] = 1., 1.
    assert error(torch.stack([-a[0], b[1]]), a, b, 'rotation').tolist() == [0., 1.]
    assert error(a, a, b, 'opacity').tolist() == [.5, .5]


def test_render_strata_select_each_field_and_its_own_view():
    effect = np.zeros((2, 2, 8))
    effect[0, 0, 2:4] = [4, 8]
    effect[1, 1, 6:] = [3, 2]
    selected, views = pairs.select_views(effect, 2)
    assert selected.tolist() == [[3, 2], [6, 7]]
    assert views.tolist() == [[0, 0], [1, 1]]
    with pytest.raises(ValueError):
        pairs.select_views(effect, 3)


def test_render_pair_projection_leaves_background_intact():
    probes = pairs.RenderPairs.__new__(pairs.RenderPairs)
    probes.raw = torch.tensor([[1., 2.], [3., 4.]])
    ref = probes.raw.clone()
    probes.image = lambda name: probes.raw.flatten()
    probes.probes = [[('cam', slice(0, 1), torch.tensor([0, 1]), ref[0], torch.tensor([.5, 0.]))]]
    for i in [0., .5, 1.]:
        y = torch.tensor([[[1.+2*i, 123.]]])
        assert probes.project(0, y).item() == i
        assert torch.equal(probes.raw, ref)


def test_render_scopes_use_same_probe_and_restore_the_scene():
    probes = pairs.RenderPairs.__new__(pairs.RenderPairs)
    probes.raw = torch.zeros(4, 5)
    probes.image = lambda name: probes.raw.sum().view(1)
    probes.slots = np.asarray([[1]])
    probes.probes = [[('cam', slice(2, 4), torch.tensor([0]), torch.zeros(1), torch.ones(1))]]
    for mode, expected in [('field', 1.), ('point', 5.), ('block', 10.)]:
        assert probes.project(0, torch.ones(1, 2, 5), mode).item() == expected
        assert not probes.raw.any()


def test_paired_contrast_and_independent_reversal():
    # 两次恢复各自保持差异，但共同偏移足以导致跨试次顺序反转。
    p = np.array([[[0., 1.]], [[1., 2.]], [[-1., 0.]]])
    summary = render_stats(p, np.zeros(1), np.zeros_like(p), np.ones(1, dtype=bool))
    assert summary['clean_error'] == 0.
    assert summary['noisy_error'] == .5
    assert summary['noisy_contrast'] == 1.
    assert summary['paired_reversal'] == 0.
    assert summary['independent_reversal'] == .5


def test_controls_cannot_cross_groups_or_exceed_caliper():
    risk = np.array([[True, False], [True, False]])
    latent = np.array([[1., 1.], [1., 3.]])
    effect = np.ones_like(latent)
    extra = np.array([[.4, .5], [.8, .9]])
    assert matches(risk, latent, effect, extra) == [[.4, .5, .4]]


def test_salience_pairs_rank_by_latent_match_and_measure_added_symbols():
    # 高影响的一半中，末两项的 latent 变化相差超过 10%，只保留第一对。
    data = dict(mse=np.array([[1., 2., 3., 4., 50., 5., 8., 40.]]),
                dc_latent_sq=np.square([1., 2., 3., 4., 10., 10.5, 20., 26.]),
                q1_energy=np.array([1., 2., 3., 4., 8., 1., 5., 6.])[None, :, None],
                q2_energy=np.array([2., 3., 4., 5., 9., 4., 8., 7.])[None, :, None])
    summary = importance_comparison([(data, {})], ['dc'], 2)
    assert summary['n'] == 1
    assert summary['median_render_ratio'] == 10.
    assert summary['median_code_ratio'] == 1.5
    assert summary['median_increment_ratio'] == pytest.approx(1/np.sqrt(3))
    assert summary['larger_increment_share'] == 0.


def test_no_untrained_suffix_in_audit():
    cfg = dict(attribute_context=True, wire_repair=True)
    phases = [dict(stage=i, phase=p, steps=10) for i in (1, 2, 3) for p in ('bootstrap', 'render')]
    saved = dict(family=THREE_FAMILY, plan=dict(channel=cfg, settings=dict(snr=10.), schedule=phases))
    assert trained_tier(dict(saved, progress=dict(step=40))) == (2, 10)
    assert trained_tier(dict(saved, progress=dict(step=34))) == (2, 4)
    with pytest.raises(ValueError):
        trained_tier(dict(saved, progress=dict(step=41)))
