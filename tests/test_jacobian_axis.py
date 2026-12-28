from types import SimpleNamespace
import numpy as np
import pytest
import torch

from gaussian_jscc.coordinated_direction import CoordinatedDirection
from gaussian_jscc.independent_direction import pad_blocks
from gaussian_jscc.jacobian_axis import (
    cost_terms, energy_parts, evaluate_terms, known_map, leading, local_energy_axes,
    net_choice, normalize_endpoints, spectrum_pair, trace)
from gaussian_jscc.jacobian_axis_eval import Replay, designs
from gaussian_jscc.jacobian_axis_fit import check_plans, train_frames
from gaussian_jscc.jacobian_axis_probe import VERSION, group_response, projected_parts
from gaussian_jscc.power_cross import centered_gram
from gaussian_jscc.progressive_power import network, section, transform


def test_complete_response_and_interactions():
    torch.manual_seed(337)
    live = torch.arange(256)[None] < torch.tensor([256, 113, 1])[:, None]
    g = torch.randn(int(live.sum()), 4, 96, dtype=torch.double)
    common = [torch.eye(w, w//4, dtype=g.dtype) for w in (16, 32, 48)]
    gram, mean = group_response(g, live, common)
    torch.testing.assert_close(gram[..., :16, :16], centered_gram(g[..., :16], live))
    torch.testing.assert_close(trace(gram).sum()+mean[..., 0].sum(), g.square().sum())
    assert gram[-1].abs().max() == 0
    assert gram[..., :16, 48:].norm() > 0
    noise = torch.randn(len(g), 96, dtype=g.dtype)
    components = projected_parts(g, noise, 3)
    torch.testing.assert_close(components.sum(-1), (g*noise[:, None]).sum(-1))


def test_split_joint_budget_and_heldout_score():
    # 24 个方向分布在三段。对独立分段和混合旋转分别检查名额收益与跨段收益。
    torch.manual_seed(102)
    a = torch.zeros(96, 24, dtype=torch.double)
    a[:4, :4] = torch.eye(4)
    a[16:24, 4:12] = torch.eye(8)
    a[48:60, 12:] = torch.eye(12)
    full = a @ a.T
    result = spectrum_pair(full[None], full[None])
    assert abs(result['fixed_test']-24) < 1e-10
    assert abs(result['joint_test']-24) < 1e-10
    all_in_one = torch.diag(torch.arange(96, dtype=torch.double))
    result = spectrum_pair(all_in_one[None], all_in_one[None])
    assert result['fixed_test'] < result['flex_test'] == result['joint_test']
    q = torch.linalg.qr(torch.randn(96, 24, dtype=torch.double)).Q
    mixed = (q @ q.T)[None]
    result = spectrum_pair(mixed, torch.eye(96, dtype=q.dtype)[None]-mixed)
    assert result['joint_fit'] > result['flex_fit'] >= result['fixed_fit']
    assert abs(result['joint_test']) < 1e-9
    assert result['joint_test'] < result['fixed_test']


def test_energy_matches_block_normalization_and_estimated_scale():
    torch.manual_seed(2048)
    counts = [256, 63, 1]
    code, live = pad_blocks(torch.randn(sum(counts), 32, dtype=torch.double), counts)
    common = torch.eye(32, 8, dtype=torch.double)
    ratio = code.new_full((3, 16, 1), 1.45)
    g = torch.randn(sum(counts), 8, 32, dtype=code.dtype)
    gram, m = group_response(torch.cat((g[..., :16], g), -1), live,
                             [common[:16, :4], common])
    response = gram[..., 16:, 16:]
    m = m[..., 1, :]
    energy = energy_parts(code, live, common)
    initial = leading(response, common.expand(3, 16, 32, 8))
    axes, history = local_energy_axes(response, m, energy, ratio, initial)
    assert history[0] > history[-1] and (history[1:] <= history[:-1]).all()
    wave, scale = known_map(code, live, common, axes, ratio)
    predicted, _ = evaluate_terms(cost_terms(response, m, energy, ratio), axes)
    torch.testing.assert_close(scale.square(), predicted)
    torch.testing.assert_close(wave.square().sum((1, 2)), code.square().sum((1, 2)))
    torch.testing.assert_close(known_map(wave, live, common, axes, ratio, 0.)[0], code)
    torch.testing.assert_close(axes.mT @ axes, torch.eye(8, dtype=axes.dtype).expand(3, 16, 8, 8))


def test_fixed_network_control_and_chunks():
    torch.manual_seed(9538)
    bank = [network(1), CoordinatedDirection(2), CoordinatedDirection(3)]
    counts = np.asarray([43, 256, 33])
    x = torch.randn(sum(counts), 96)
    live_x, live = pad_blocks(x, counts)
    sent = []
    frames = {}
    for k, layer in enumerate(bank, 1):
        wire, frame, ratio = net_choice(layer, live_x[..., section(k)], live, torch.cat(sent, -1) if sent else None)
        frames[k] = dict(network=frame, ratio=ratio)
        sent.append(wire)
    link = Replay(SimpleNamespace(counts=counts), frames, bank)
    labels = designs(3)['matched']
    y = link.apply(x, labels, 1, audit=True)
    reference = transform(x, torch.full((len(x),), 3), counts, bank, None, 2)
    torch.testing.assert_close(y, reference, rtol=2e-5, atol=1e-5)
    torch.testing.assert_close(link.apply(y, labels, 3, 0.), x, rtol=2e-5, atol=1e-5)
    obs = y+torch.randn_like(y)*.2
    torch.testing.assert_close(link.apply(obs, labels, 1, .04), link.apply(obs, labels, 3, .04))


def test_pooled_direction_and_only_changed_segment():
    d = torch.diag(torch.arange(1., 17., dtype=torch.double))[None, None]
    m = torch.zeros(1, 1, 2, dtype=torch.double)
    v, _ = normalize_endpoints([d, d*200], [m, m], [136., 27200.])
    torch.testing.assert_close(v, d/136)
    forms, _ = train_frames({1: d, 2: d*200}, {1: m, 2: m}, [136., 27200.],
                            (d.new_ones(1), d.new_zeros(1), d*0),
                            d.new_full((1, 1, 1), 1.45), torch.eye(16, 4, dtype=d.dtype)[None, None])
    torch.testing.assert_close(forms['q1'], forms['pool'])
    assert designs(3)['s2_q3'] == ['q1', 'q3', 'q3']
    assert designs(2)['s1_q3'] == ['q3', 'q2']
    assert designs(3)['last_only'] == ['network', 'network', 'q3']


def test_check_plan_rejects_leakage_and_different_prefix():
    shared = dict(check=VERSION, scene='truck', ply='ply', training_views=['train'], training_draws=[0],
                  views=['val'], draws=[3], blocks=2, ids='a', probes=4, geometry_draw=3,
                  fit_geometry=55, snr_db=10, geometry={}, layout='uniform')
    p = {i: dict(shared, stage=i, base=[0]*i, prefix=[1]*i, hashes=[3]*i) for i in (1, 2, 3)}
    check_plans(p)
    p[2]['hashes'][0] = 4
    with pytest.raises(ValueError):
        check_plans(p)
    p[2]['hashes'][0] = 3
    shared['views'].append('train')
    with pytest.raises(ValueError):
        check_plans(p)


def test_packet_roundoff_is_removed_before_replay(tmp_path):
    from dataclasses import replace
    from gaussian_jscc.jacobian_axis_probe import pin_packet, replay_packet
    from gaussian_jscc.online_geometry import ReceptionResult
    from gaussian_jscc.direction_distill_replay import packet_digest
    old = ReceptionResult(torch.full((17, 3), .5), torch.ones(6), torch.ones(1, 3),
                          .1, .1, {}, None, None, None)
    sample = torch.randn(17, 96)
    eps = torch.randn_like(sample)
    path = tmp_path/'rx.pt'
    checksum = pin_packet(path, old)
    new = replace(old, unit=old.unit+2.**-24)
    assert packet_digest(sample, eps, old) != packet_digest(sample, eps, new)
    fixed = replay_packet(path, new, checksum)
    assert packet_digest(sample, eps, old) == packet_digest(sample, eps, fixed)
    with pytest.raises(AssertionError):
        replay_packet(path, replace(old, unit=old.unit+.0001), checksum)
    with pytest.raises(ValueError):
        replay_packet(path, old, 'bad')
