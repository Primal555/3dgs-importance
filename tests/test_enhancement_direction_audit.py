import numpy as np
import pytest
import torch

from gaussian_jscc.block_direction import RATIO
from gaussian_jscc.coordinated_direction import CoordinatedDirection, FIXED
from gaussian_jscc.enhancement_direction_audit import (
    captured, gram_parts, heldout_axes, ideal_cost, mass, measure, peer_capture, point_weighting,
    top_response_blocks)
from gaussian_jscc.enhancement_probe import block_sample, heldout_folds, probe_folder


def test_probe_cannot_replace_validation_or_completed_folds(tmp_path):
    key = 'q3/eval/truck/uniform'
    with pytest.raises(ValueError):
        probe_folder(tmp_path, tmp_path/'sample'/'..', key)
    audit = tmp_path/'sample'
    folder = probe_folder(tmp_path, audit, key)
    folder.mkdir(parents=True)
    (folder/'complete.json').write_text('{}')
    with pytest.raises(ValueError):
        probe_folder(tmp_path, audit, key)
from gaussian_jscc.progressive_power import ENDS, network, transform


def test_complete_block_sampling_and_disjoint_views():
    counts = np.array([4, 19, 1, 256, 14])
    ids, rows = block_sample(counts, 3, 42)
    membership = np.repeat(np.arange(len(counts)), counts)
    assert len(set(ids)) == 3
    np.testing.assert_array_equal(rows, np.flatnonzero(np.isin(membership, ids)))
    folds = heldout_folds(dict(views=list(range(32)), draws=[1, 2, 3, 4]))
    assert len(set(folds[0][1]+folds[1][1])) == 32
    assert set(folds[0][1]).isdisjoint(folds[1][1])
    with pytest.raises(ValueError):
        heldout_folds(dict(views=[1, 2], draws=[5, 5]))


def test_mean_and_difference_include_cross_point_terms():
    g = torch.randn(1, 48, 1, 4, dtype=torch.double)
    live = torch.tensor([[True, True]+[False]*14]*2+[[True]+[False]*15]).view(1, -1)
    g[0, 1] = g[0, 0]
    g[0, 17] = -g[0, 16]
    mean, diff = gram_parts(g, live)
    torch.testing.assert_close(mass(mean+diff).sum(), g[live].square().sum())
    assert not diff[0, 0].any() and not mean[0, 1].any() and not diff[0, 2].any()


def test_sensitive_blocks_selected_on_independent_fold():
    a = torch.ones(3, 10)
    b = a.clone()
    a[:, 0], b[:, 1] = 9., 7.
    a[1, 1], b[1, 0] = 2., 4.
    result = top_response_blocks((a, b))
    assert result['share'] == pytest.approx(2/34)
    assert result['top_cost'] == 3.
    assert result['rest_cost'] == 1.


def test_other_group_average_and_heldout_choice():
    axes = torch.eye(4, dtype=torch.double)[:3, :, None][None]
    gram = axes @ axes.mT
    own = heldout_axes(gram, axes[0, 0])
    valid = torch.tensor([[True, True, True]])
    torch.testing.assert_close(captured(gram, own), mass(gram))
    assert not peer_capture(gram, own, valid).any()
    # 用别组的响应拟合时，对当前测试组无任何覆盖。
    assert not captured(gram, heldout_axes(gram.roll(1, 1), axes[0, 0])).any()
    valid[:, -1] = False
    gram = gram[:, :1].expand_as(gram)
    torch.testing.assert_close(peer_capture(gram, axes, valid)[valid], torch.tensor([0., 1.]).double())


def test_ideal_cost_matches_explicit_channel_jacobian():
    torch.manual_seed(81)
    n, d = 3, 4
    eye = torch.eye(d, dtype=torch.double)
    common, local = eye[:, :1], eye[:, 2:3]
    g = torch.randn(1, 16, 7, d, dtype=torch.double)
    live = torch.arange(16)[None] < n
    mean, diff = gram_parts(g, live)
    scale = torch.tensor([1.13], dtype=torch.double)
    predicted = ideal_cost(mean, diff, common, local, scale)
    avg = torch.ones(n, n, dtype=torch.double)/n
    correction = (torch.kron(avg, eye+(1/RATIO-1)*common @ common.T)
                  + torch.kron(torch.eye(n)-avg, eye+(1/FIXED-1)*local @ local.T))
    full = g[0, :n].transpose(0, 1).flatten(1)
    torch.testing.assert_close(predicted.squeeze(), (full @ correction*scale).square().sum())


@pytest.mark.parametrize('stage', [2, 3])
def test_mixed_frozen_replay_and_masking(stage):
    torch.manual_seed(123)
    models = [network(1), CoordinatedDirection(2), CoordinatedDirection(3)]
    with torch.no_grad():
        models[stage-1].rotation.normal_(std=.08)
        models[stage-1].local[-1].weight.normal_(std=.25)
    counts = torch.tensor([8, 1, 38, 256, 21])
    tiers = torch.randint(1, 4, (int(counts.sum()),))
    tiers[:8] = 1
    tiers[8] = 3
    valid = torch.arange(96) < torch.tensor(ENDS)[tiers, None]
    clean = torch.randn(len(tiers), 96)*valid
    sent = transform(clean, tiers, counts, models, None, 2)
    raw = dict(tiers=tiers, counts=counts, clean=clean, sent=sent, variance=.05)
    folds = []
    for draw in range(2):
        obs = sent+torch.randn_like(clean)*(.05**.5)*valid
        decoded = transform(obs, tiers, counts, models, .05, 2)
        folds.append(dict(observation=obs, recovered=decoded, draw=draw, views=[draw],
                          jacobian=torch.randn(len(tiers), 4, 96)))
    result = measure(raw, folds, models[stage-1])['pooled']
    if stage == 3:
        weights = point_weighting(raw, folds, models[stage-1])
        assert weights['raw']['chosen'] == pytest.approx(result['ideal']['chosen'])
        stretched = [dict(v, jacobian=v['jacobian']*torch.linspace(1., 9., len(tiers))[:, None, None])
                     for v in folds]
        changed = point_weighting(raw, stretched, models[stage-1])
        assert changed['point_normalized'] == pytest.approx(weights['point_normalized'])
    assert 0 < result['mean_share'] < 1 and result['groups'] > 0
    assert all(0 <= f <= 1+1.e-6 for f in result['coverage'].values())
    folds[0]['jacobian'][tiers < stage] *= 10000
    assert result == measure(raw, folds, models[stage-1])['pooled']
    folds[0]['draw'] = folds[1]['draw']
    with pytest.raises(ValueError):
        measure(raw, folds, models[stage-1])
