from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import directional_supervision as supervision
from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.context_wire_calibration import BlockReplay
from gaussian_jscc.directional_protection import DirectionalProtection, block_transfer, redistribute
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage, frozen_digest
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.training import full_scene_step
from test_spatial_content import activate, content
from test_spatial_variants import variant
from test_wire_prefix_repair import forward, pair


@torch.no_grad()
def perturb(module):
    for layer in module.layers:
        layer.mix.normal_(std=.12)
        for head in (layer.first, layer.second):
            head[-1].weight.normal_(std=.3)


@pytest.mark.parametrize('width', [16, 32, 48])
def test_energy_inverse_and_tied_parameters(width):
    torch.manual_seed(42)
    m = DirectionalProtection(width)
    x = torch.randn(4, 17, width)
    x[0] = 0.
    x[1] *= 1.e-7
    assert torch.equal(x, m(x))
    perturb(m)
    z = m(x)
    torch.testing.assert_close(x.square().sum(-1), z.square().sum(-1), rtol=2.e-6, atol=1.e-18)
    assert not torch.equal(z, x)
    torch.testing.assert_close(m.inverse(z), x, rtol=2.e-6, atol=2.e-6)
    torch.testing.assert_close(m.ideal_conditions(x, z), x, rtol=2.e-6, atol=2.e-6)
    noisy = z + .22*torch.randn_like(z)
    assert not torch.equal(m.inverse(noisy), m.ideal_conditions(x, noisy))
    (m.inverse(noisy)-x).square().mean().backward()
    assert all(p.grad.isfinite().all() and p.grad.norm() > 0 for p in m.parameters())


def test_block_power_moves_energy_across_points_only_inside_each_block():
    # 两个点共用十个能量单位。将功率比从 1:9 改成 4:9。
    x = torch.tensor([[[1., 0.], [0., 3.], [0., 0.]], [[0., 0.], [2., 0.], [0., 0.]]])
    log_scale = torch.tensor([[2., 1., 1.], [1., 1.5, 1.]]).log().unsqueeze(-1)
    assert torch.equal(redistribute(x, log_scale), x)
    z = redistribute(x, log_scale, block_power=True)
    total, moved, drift = block_transfer(x, z)
    torch.testing.assert_close(total, torch.tensor([10., 4.], dtype=torch.float64))
    torch.testing.assert_close(moved, torch.tensor([40./13-1, 0.], dtype=torch.float64))
    assert drift.max() < 1.e-6
    torch.testing.assert_close(redistribute(z, -log_scale, block_power=True), x)


@pytest.mark.parametrize('width', [16, 32, 48])
def test_block_isolation_inverse_and_permutation(width):
    torch.manual_seed(99)
    m = DirectionalProtection(width, block_power=True)
    x = torch.randn(4, 256, width)
    x[0] = 0.
    x[1, 1:] = 0.
    x[2, ::3] = 0.
    assert torch.equal(x, m(x))
    perturb(m)
    with pytest.raises(ValueError):
        m(x.flatten(0, 1))
    z = m(x)
    total, moved, drift = block_transfer(x, z)
    assert drift.max() < 1.e-6
    assert moved[1] < 1.e-6 and (moved[2:] > .001*total[2:]).all()
    assert not z[x == 0].any()
    torch.testing.assert_close(m.inverse(z), x, rtol=2.e-6, atol=2.e-6)
    torch.testing.assert_close(m.ideal_conditions(x, z), x, rtol=2.e-6, atol=2.e-6)
    torch.testing.assert_close(m(x[2:3]), z[2:3])
    order = torch.randperm(256)
    torch.testing.assert_close(m(x[:, order]), z[:, order])
    rx = z + .22*torch.randn_like(z).masked_fill(x == 0, 0.)
    y = m.inverse(rx)
    torch.testing.assert_close(m.inverse(rx[2:3]), y[2:3])
    torch.testing.assert_close(m.inverse(rx[:, order]), y[:, order])
    (y-x).square().mean().backward()
    assert all(p.grad.isfinite().all() and p.grad.norm() > 0 for p in m.parameters())


@pytest.fixture(params=[False, True], ids=['point', 'block'])
def protected(content, request):
    _, geom, f, q = content
    base = variant(content, 'split')
    expected_rng = torch.get_rng_state()
    torch.manual_seed(42)
    cfg = replace(base.layer_config, directional_protection=True, block_directional_power=request.param)
    model = LayeredAttributeCodec(base.semantic, cfg)
    model.eval().set_scene_geometry(geom)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert 'directional_protection' not in base.layer_config.to_dict()
    assert ('block_directional_power' in cfg.to_dict()) == request.param
    assert type(cfg)(**cfg.to_dict()) == cfg
    assert model.identity() != base.identity()
    assert torch.equal(forward(model, f, q)[1], forward(base, f, q)[1])
    activate(model)
    for layer in model.protection:
        perturb(layer)
    return model, geom, f, q


@torch.no_grad()
def test_packet_prefix_and_replay(protected, tmp_path):
    model, geom, f, q = protected
    data = masked_batch(model, f, q)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    wire = forward(model, f, q, True)[2]
    z, scales = wire['transmitted'], wire['scales']
    assert not torch.equal(z, wire['canonical'])
    torch.testing.assert_close(wire['canonical_received'], wire['canonical'], rtol=2.e-6, atol=2.e-6)
    assert not z[~model.symbol_mask(q, z.size(-1))].any()
    for k in (1, 2):
        prefix, gains = model.encode(data[..., 59:], q.clamp_max(k), 10., xyz=xyz)
        assert torch.equal(z[..., :model.prefix_widths[k]], prefix)
        assert torch.equal(scales[:, :k], gains)
    rx = model.transmit(z, 10.).masked_fill(~model.symbol_mask(q, z.size(-1)), 0.)
    y, _ = model.receive(rx, scales, q, xyz, 10., noise_variance=.05)
    dirty = rx.masked_fill(~model.symbol_mask(q, z.size(-1)), float('nan'))
    torch.testing.assert_close(model.receive(dirty, scales, q, xyz, 10.)[0], y)
    replay = BlockReplay(model, rx, scales, q, xyz, .05**.5)
    torch.testing.assert_close(replay.decode(2, (1., 1.)), model.semantic.decode(y, q > 0, xyz))
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)], geometry=geom,
                            name='fixture', raw=f.reshape(-1, 59))
    for clean in (False, True):
        folder = tmp_path/str(clean)
        size, _ = export_packet(model, scene, [data], [q], 10., 42, folder, noiseless=clean)
        assert size['payload_complex_symbols'] == int(torch.tensor([0, 8, 24, 48])[q].sum())
        expected, _ = decode_cached(model, scene, [data], [q], 10., 42, noiseless=clean)
        torch.testing.assert_close(receive_packet(model, folder), expected)
    q1 = q.clamp_max(1)
    _, stats = decode_cached(model, scene, [data], [q1], 10., 42, noiseless=True, record_symbols=True)
    if model.layer_config.block_directional_power:
        assert 0 < stats['block_power']['q1']['transfer_fraction'] < 1
        assert stats['block_power']['q1']['peak_relative_error'] < 1.e-6
    else:
        assert 'block_power' not in stats


def test_directional_replay_and_calibration(protected, monkeypatch):
    model, geom, f, layout = protected

    def probes(points, cameras, scene, count, rng):
        return torch.randn(count, *points.shape, generator=rng)
    monkeypatch.setattr(supervision, 'pixel_probes', probes)

    class Render:
        def backward_scene(self, points):
            loss = points.square().mean()
            loss.backward()
            return loss.detach()

    cameras = [SimpleNamespace(image_name=i) for i in range(6)]
    for tier in range(1, 4):
        q = layout.clamp_max(tier)
        data = masked_batch(model, f, q)
        opt = configure_stage(model, tier, 1.e-4)
        model.train()
        frozen = frozen_digest(model)
        calibration = {}
        task = supervision.DirectionalUpdate(Render(), model, tier, None, cameras, 10., 993, calibration)

        def batch(d, q):
            pred, y, wire = model.forward_cached(d[..., :59], d[..., 59:], q, 10.)
            raw = pred[q > 0]
            if torch.is_grad_enabled():
                task.observe(raw, q, wire)
            return raw, y.square().mean()+wire['wire_loss'], {}

        full_scene_step(model, [(data, q)]*2, geom, 10., 'awgn', task, batch_forward=batch)
        grad = [p.grad.clone() for p in model.encoders[tier-1].parameters() if p.grad is not None]
        stats = task.finish()
        assert stats['gradient_ratio'] == pytest.approx(.2)
        assert stats['projected_noise_ratio'] > 0 and stats['ideal_condition_ratio'] > 0
        assert 0 < stats['radial_sensitivity_share'] < 1
        assert all(torch.equal(a, b) for a, b in zip(grad, (p.grad for p in model.encoders[tier-1].parameters()
                                                           if p.grad is not None), strict=True))
        opt.step()
        assert frozen == frozen_digest(model)


@pytest.mark.parametrize('finite', [False, True])
def test_q1_render_grouping_preserves_noise_masks_replay_and_gradients(protected, monkeypatch, finite):
    model, geom, f, layout = protected
    q = layout.clamp_max(1)
    data = masked_batch(model, f, q)
    pieces, labels = [data, data[:1], data], [q, q[:1], q]
    opt = configure_stage(model, 1, 1.e-4)
    model.train()
    monkeypatch.setattr(supervision, 'pixel_probes', lambda p, c, s, n, g:
                        torch.randn(n, *p.shape, generator=g))

    class Render:
        def backward_scene(self, points):
            self.points = points.detach()
            loss = points.square().mean()
            loss.backward()
            return loss.detach()

    def run(groups):
        torch.manual_seed(719)
        opt.zero_grad(set_to_none=True)
        batches, tiers, chunks = entry.group_q1_render(pieces, labels, groups)
        render = Render()
        task = (render if finite else supervision.DirectionalUpdate(
            render, model, 1, None, [SimpleNamespace(image_name=i) for i in range(5)], 10., 447, {}))

        def forward_group(d, t, sizes):
            pred, y, wire = model.forward_cached(d[..., :59], d[..., 59:], t, 10., noiseless=finite,
                                                 q1_chunks=sizes if groups > 1 else None)
            rows = pred[t > 0]
            if not finite and torch.is_grad_enabled():
                task.observe(rows, t, wire, q1_chunks=sizes if groups > 1 else None)
            return rows, y[t > 0].square().mean()+wire.get('wire_loss', 0.), {}

        loss, _ = full_scene_step(model, list(zip(batches, tiers)), geom, 10., 'none' if finite else 'awgn',
                                  task, batch_forward=forward_group, batch_contexts=chunks)
        if not finite:
            stats = task.finish()
            loss = loss + stats['weighted_loss']
        grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        return torch.get_rng_state(), render.points, loss, grads

    a, b = run(1), run(2)
    assert torch.equal(a[0], b[0])
    for ref, actual in zip(a[1:], b[1:]):
        torch.testing.assert_close(actual, ref, rtol=2.e-5, atol=2.e-6)


def test_dynamic_direction_remeasures_each_update():
    calibration = dict(target_ratio=1.)
    weights = []
    for magnitude in (1., 1.e-3, 10.):
        task = object.__new__(supervision.DirectionalUpdate)
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.tensor([3., 4.])*magnitude
        main = p.grad.clone()
        task.params, task.grad = [p], [torch.tensor([4., -3.])]
        task.calibration, task.offset = calibration, 2
        task.probe, task.sums, task.cameras = torch.ones(2), torch.ones(7), []
        stats = task.finish()
        assert stats['gradient_ratio'] == pytest.approx(1.)
        assert stats['gradient_cosine'] == pytest.approx(0., abs=1.e-6)
        assert torch.allclose((p.grad-main).norm(), main.norm())
        weights.append(stats['weight'])
    assert weights == pytest.approx([2., .002, 20.])
    assert calibration == dict(target_ratio=1.)


def test_dynamic_direction_global_schedule_and_bootstrap():
    opts = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
            '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
            '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150 '
            '--spatial-content --spatial-variant split --directional-protection --through-tier 1').split()
    def make(extra):
        plan = entry.prepare(entry.parser().parse_args(opts+extra))[-1]
        plan['selected_scenes'] = [dict(role='train') for _ in range(3)]
        return plan
    old = make([])
    dynamic = ['--dynamic-direction-from', 'bootstrap.pt', '--q1-render-groups', '8']
    plan = make(dynamic)
    config = plan['directional_protection']
    assert config['uniform_updates'] == 375 and config['mixed_updates'] == 93
    assert config['views_per_probe'] == 4 and config['gradient_ratio'] == 1.
    assert config['stride_global_awgn'] == 2 and 'stride_per_scene' not in config
    visits = entry.context_visits(250, 50)
    selected = supervision.selected_steps(visits, 3, dynamic=True)
    noisy = [i+1 for i in range(1122) if not visits[i//3][0]]
    assert sorted(selected) == noisy[::2]
    assert [sum((k-1)%3 == j for k in selected) for j in range(3)] == [156]*3
    progress = dict(phase_index=0, step=14400, phase_step=14400)
    parent = dict(plan=old, family=old['version'], optimizer={}, progress=progress)
    entry.check_direction_bootstrap(parent, plan)
    entry.check_direction_bootstrap(dict(parent, progress=dict(progress, step=18000, phase_step=18000)), plan)
    with pytest.raises(ValueError):
        make(dynamic+['--block-directional-power'])
    with pytest.raises(ValueError):
        entry.check_direction_bootstrap(dict(parent, progress=dict(phase_index=1, step=18001, phase_step=1)), plan)
    with pytest.raises(ValueError):
        entry.check_direction_bootstrap(dict(parent, plan=make(['--snr', '5'])), plan)
    with pytest.raises(ValueError):
        entry.resume_plan(old, plan)
    assert entry.resume_plan(plan, plan) == plan


def test_directional_schedule_and_comparison(monkeypatch):
    cli = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
           '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
           '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150 '
           '--spatial-content --spatial-variant split --local-response-weight .1').split()
    def make(extra):
        plan = entry.prepare(entry.parser().parse_args(cli+extra))[-1]
        plan.update(selected_scenes=[], scene_records={})
        return dict(plan=plan)
    monkeypatch.setattr(paired, 'load', lambda x:x)
    monkeypatch.setattr(paired, 'restore_context', lambda p, r, d, through: through)
    base = make([])
    new = make(['--directional-protection', '--through-tier', '1'])
    p = new['plan']
    assert p['total_updates'] == 19122
    sched = p['directional_protection']
    assert sched['uniform_updates'] + sched['mixed_updates'] == 117 and sched['mixed_updates'] > 0
    assert paired.channel_pair(base, new, {}, 'cpu') == dict(baseline=1, spatial=1)
    adaptive = make(['--directional-protection', '--through-tier', '1', '--dynamic-direction-from', 'bootstrap.pt'])
    assert paired.channel_pair(base, adaptive, {}, 'cpu') == dict(baseline=1, spatial=1)
    with pytest.raises(ValueError):
        make(['--block-directional-power'])
    block = make(['--directional-protection', '--block-directional-power', '--through-tier', '1',
                  '--q1-render-groups', '2'])
    other = block['plan']
    assert other['q1_render_groups'] == 2 and 'q1_render_groups' not in p
    assert other['channel'] == dict(p['channel'], block_directional_power=True)
    for k in ('schedule', 'settings', 'wire_repair', 'bootstrap_objective', 'objective', 'total_updates'):
        assert other[k] == p[k]
    assert paired.channel_pair(base, block, {}, 'cpu') == dict(baseline=1, spatial=1)
    for archived in (p, other):
        faster = dict(archived, q1_render_groups=8)
        assert entry.resume_plan(archived, faster) == archived
        assert faster['q1_render_groups'] == 8
        with pytest.raises(ValueError):
            entry.resume_plan(archived, dict(faster, settings=dict(faster['settings'], snr=5.)))
    with pytest.raises(ValueError):
        entry.resume_plan(p, other)
    with pytest.raises(ValueError):
        entry.resume_plan(base['plan'], dict(base['plan'], q1_render_groups=8))
    other['directional_protection'] = sched
    with pytest.raises(ValueError):
        paired.channel_pair(base, block, {}, 'cpu')
    base['plan']['settings']['snr'] = 5.
    with pytest.raises(ValueError):
        paired.channel_pair(base, new, {}, 'cpu')
