import copy
import math
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import directional_gradient_audit as audit
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.directional_gradient_audit import RATIOS, branches, cadence
from gaussian_jscc.progressive_attribute_channel import configure_stage
from test_directional_protection import content, pair, perturb, protected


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


def test_grid_shares_baseline_and_resets_adam():
    layer, _, opt = fixture()
    extra = {n: [torch.full_like(p, factor) for p in layer.parameters()]
             for n, factor in [(4, -1.), (16, 1.), (32, -1.)]}
    cosine, results = audit.branch_grid(layer, opt, extra, 24., [0., .5, .7, 1.])
    assert len(results) == 10 and cosine[16] == pytest.approx(1.)
    assert cosine[4] == pytest.approx(-1.)
    for row, _ in results:
        assert row['measured'] == pytest.approx(row['ratio'])
    for (_, a), (_, b) in zip(results[1:4], results[7:], strict=True):
        assert all(torch.equal(a[k], b[k]) for k in a)
    assert all(int(s['step']) == 4 for s in opt.state.values())


@torch.no_grad()
def test_cached_decoding_matches_original_after_changing_protection(protected):
    model, geom, f, layout = protected
    scene = SimpleNamespace(geometry=geom)
    q = layout.clamp_max(1)
    data = masked_batch(model, f, q)
    packet = audit.cache_packet(model, data, q)
    perturb(model.protection[0])
    x, active, wire = audit.decode(model, scene, data, q, torch.Generator().manual_seed(63))
    y, keep, other = audit.decode_packet(model, scene, packet, q, torch.Generator().manual_seed(63))
    assert torch.equal(active, keep) and torch.equal(x, y)
    for key in ('canonical', 'transmitted', 'received', 'canonical_received'):
        assert torch.equal(wire[key], other[key])


def test_nested_probes_keep_original_four_view_noise(protected, monkeypatch):
    model, _, _, _ = protected
    cameras = list(range(32))
    task = SimpleNamespace(backward_scene=lambda pts: 1.)
    base = audit.direction.DirectionalUpdate
    args = (task, model, 1, None, cameras, 10., 313, dict(weight=0.))
    obj = audit.PairedProbes(base, [4, 16, 32], *args)
    points = torch.ones(3, 59)

    def fake_probes(pts, cams, scene, count, rng):
        return torch.rand(len(cams), *pts.shape, generator=rng).sum(dim=0, keepdim=True)

    monkeypatch.setattr(audit, 'pixel_probes', fake_probes)
    monkeypatch.setattr(audit.direction, 'pixel_probes', fake_probes)
    original = base(*args)
    original.backward_scene(points)
    obj.backward_scene(points)
    assert torch.equal(obj.probes[4].probe, original.probe)
    assert obj.probes[4].cameras == original.cameras
    for n, probe in obj.probes.items():
        assert probe.cameras == obj.probes[32].cameras[:n]
        assert torch.equal(probe.rng.get_state(), original.rng.get_state())


def test_grouped_view_losses_match_mean_before_calibration(protected, monkeypatch):
    model, _, f, layout = protected
    opt = configure_stage(model, 1, 1.e-4)
    model.eval()
    q = layout.clamp_max(1)
    data = masked_batch(model, f, q)
    pred, _, wire = model.forward_cached(f, data[..., 59:], q, 10.)
    raw = pred[q > 0]
    cameras = [SimpleNamespace(image_name=i) for i in range(32)]
    task = SimpleNamespace(backward_scene=lambda points: 1.)
    obj = audit.PairedProbes(audit.direction.DirectionalUpdate, [4, 16, 32], task, model, 1,
                             None, cameras, 10., 313, dict(weight=0.), compare_groups=True)

    def signs(points, views, scene, count, rng):
        samples = [torch.randn(points.shape, generator=rng)*(camera.image_name+1) for camera in views]
        return torch.stack(samples).sum(0, keepdim=True)/math.sqrt(len(samples))

    monkeypatch.setattr(audit, 'pixel_probes', signs)
    obj.backward_scene(raw.detach())
    noise = obj.parts[0].rng.get_state()
    assert not torch.equal(noise, torch.Generator().manual_seed(313).get_state())
    assert all(torch.equal(p.rng.get_state(), noise) for p in obj.active)
    obj.observe(raw, q, wire)
    raw.square().mean().backward()
    main = audit.flatten(p.grad for p in model.protection[0].parameters())
    obj.finish()
    assert torch.equal(main, audit.flatten(p.grad for p in model.protection[0].parameters()))
    for n in (16, 32):
        parts = obj.parts[:n//4]
        key = f'grouped_{n}'
        grouped = obj.probes[key]
        assert grouped.cameras == obj.probes[n].cameras
        expected = sum(p.probe for p in parts)/math.sqrt(len(parts))
        torch.testing.assert_close(obj.probes[n].probe, expected, atol=1e-5, rtol=1e-5)
        assert obj.metrics[key]['loss'] == pytest.approx(sum(float(p.sums[0]) for p in parts)/len(parts)/len(raw))
        torch.testing.assert_close(audit.flatten(grouped.grad),
                                   sum(audit.flatten(p.grad) for p in parts)/len(parts))
    _, grid = audit.branch_grid(model.protection[0], opt, {k: p.grad for k, p in obj.probes.items()},
                                float('inf'), [0., 1.])
    assert len(grid) == 6
    assert all(row['measured'] == pytest.approx(1., abs=1.e-6) for row, _ in grid[1:])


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
