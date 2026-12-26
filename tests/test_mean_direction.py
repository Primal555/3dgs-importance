from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.block_direction import BlockStretch, Segment, pool_frames
from gaussian_jscc.block_direction_replay import energy_by_group
from gaussian_jscc.direction_gram import validation
from gaussian_jscc.independent_direction import SharedDirection
from gaussian_jscc.independent_direction_replay import predicted_signals
from gaussian_jscc.mean_direction import MeanResidualStretch, split_signals


def example(counts=(1, 17, 31, 256)):
    n = sum(counts)
    seg = Segment.from_packet(torch.arange(n) % 3+1, counts, 1)
    rng = torch.Generator().manual_seed(127)
    common = torch.linalg.qr(torch.randn(16, 4, generator=rng)).Q
    target = torch.linalg.qr(torch.randn(n, 16, 4, generator=rng)).Q
    valid = torch.arange(n) % 5 != 0
    z = torch.randn(n, 16, generator=rng)
    eps = torch.randn(4, n, 16, generator=rng)*.2
    return common, z, eps, seg, target, valid


def test_mean_is_decodable_before_choosing_residual_direction():
    common, z, eps, seg, target, valid = example()
    local = pool_frames(target, valid, seg.groups(16))
    layer = MeanResidualStretch(seg, local, common)
    assert layer.sizes.tolist() == [1, 16, 1, 16, 15]+[16]*16
    sent, factor = layer.send(z)
    torch.testing.assert_close(energy_by_group(sent, seg), energy_by_group(z, seg))
    got, inferred = layer.receive(sent, 0.)
    torch.testing.assert_close(got, z, atol=2.e-6, rtol=2.e-6)
    torch.testing.assert_close(inferred, factor)
    starts = layer.sizes.cumsum(0)-layer.sizes
    mu = torch.stack([x.mean(0) for x in z.double().split(layer.sizes.tolist())])
    torch.testing.assert_close(layer.mean_cue(sent), mu/factor[seg.ids[starts], None])
    obs = sent+eps
    x, scales = layer.receive(obs, .04)
    for i, row in enumerate(obs):
        xi, ci = layer.receive(row, .04)
        torch.testing.assert_close(x[i], xi)
        torch.testing.assert_close(scales[i], ci)
    local[1] = common
    with pytest.raises(ValueError):
        MeanResidualStretch(seg, local, common)


def test_split_matches_explicit_joint_projection_and_noise_correction():
    common, z, eps, seg, target, valid = example([5])
    local = pool_frames(target, valid, seg.groups(16))
    layer = MeanResidualStretch(seg, local, common)
    m = torch.full((5, 5), .2, dtype=torch.float64)
    p, q = common.double(), local[0].double()
    h = torch.kron(m, p @ p.T)+torch.kron(torch.eye(5)-m, q @ q.T)
    assert torch.trace(h).item() == pytest.approx(5*4)
    obs = (z+eps).double()
    hi = obs.flatten(1) @ h
    lo = obs.flatten(1)-hi
    a = (hi.square().sum(1)-.04*20).clamp_min(0)
    b = (lo.square().sum(1)-.04*60).clamp_min(0)
    factor = ((a+b)/(a*.75**2+b)).sqrt()
    recovered, scale = layer.receive(obs, .04)
    torch.testing.assert_close(scale[:, 0], factor)
    torch.testing.assert_close(recovered.flatten(1), (hi*.75+lo)*factor[:, None])


def test_replay_preserves_both_controls_and_equal_directions_collapse():
    common, z, eps, seg, target, valid = example()
    clean, noisy, audit = split_signals(common, z, eps, .04, seg, target, valid)
    assert set(clean) == set(noisy) == {'natural', 'common', 'local16', 'split16'}
    assert audit['groups'] == 21 and audit['split16']['full_groups_with_signal'] == 18
    for value in clean.values():
        torch.testing.assert_close(value, z[None], atol=2.e-6, rtol=2.e-6)
    torch.testing.assert_close(noisy['natural'], z+eps)
    global_frame = common.expand(len(z), -1, -1)
    local = pool_frames(target, valid, seg.groups(16))
    for name, frame in [('common', global_frame), ('local16', local)]:
        layer = BlockStretch(seg, frame)
        torch.testing.assert_close(noisy[name], layer.receive(layer.send(z)[0]+eps, .04)[0])
    same = MeanResidualStretch(seg, global_frame, common)
    torch.testing.assert_close(noisy['common'], same.receive(same.send(z)[0]+eps, .04)[0])
    _, zeros, audit = split_signals(common, z*0, eps*0, 0., seg, target, valid)
    assert audit['mean_energy_fraction'] == 0 and not zeros['split16'].any()


def test_previous_inference_path_still_scores_independent_directions(tmp_path):
    _, z, eps, seg, target, valid = example([17])
    hashes = {'layer_01.pt': 'a', 'truck/directions.pt': 'b', 'truck/plan.json': 'c'}
    spec = dict(pilot_views=[1], views=[3], pilot_draws=list(range(8)), attribute_draws=[81],
                fit_probes_per_draw=8, validation_probes_per_draw=2, selection_seed=42, geometry_draw=99)
    path = tmp_path/'validation.pt'
    torch.save(dict(plan=validation('truck', hashes, spec), gram=torch.eye(16).repeat(len(z), 1, 1)), path)
    args = SimpleNamespace(eval_chunk=1, mixed_checkpoint=None)
    clean, noisy, audit = predicted_signals(args, SharedDirection(torch.eye(16)), z, eps[:1], .04,
                                            seg, 'truck', spec, target, valid, None, {}, (path, hashes))
    assert 'independent' in clean and 'matched' in noisy
    assert audit['validation']['coverage']['independent'] == pytest.approx(.25)
