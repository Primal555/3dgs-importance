from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import q1_direction_experiment as experiment
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.context_gain import GainNormalizer
from gaussian_jscc.data import Geometry
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_scene import Source
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, configure_stage
from gaussian_jscc.q1_direction_evaluation import summarize, compare
from gaussian_jscc.q1_direction_link import Delivery, channel_forward, gain_channel, coordinate_draw, pack_rows
from gaussian_jscc.q1_direction_training import visits, render_step, sample_indices
from gaussian_jscc.semantic_attribute_codec import fit_loss_scales
from test_spatial_content import content, activate
from test_wire_prefix_repair import pair


def dry(arm):
    args = ('--root . --out unused --initial x --attribute x --snapshot x --center-run x --source x '
            '--semantic-checkpoint x --gain-checkpoint x --dry-run --arm '+arm)
    return experiment.prepare(experiment.parser().parse_args(args.split()))


def test_matched_schedule_and_no_labels():
    _, _, _, a = dry('control')
    _, _, _, b = dry('direction')
    assert a['schedule'] == b['schedule'] and a['total_updates'] == b['total_updates'] == 19122
    assert b['direction']['labels'] == 'none'
    assert b['channel'].pop('learned_q1_direction') and a['channel'] == b['channel']
    for p in b['schedule']:
        rows = visits(p, 3)
        assert len(rows)*3 == p['steps']
        for mixed in (False, True):
            assert [i for _, m, i in rows if m == mixed] == list(range(sum(m == mixed for _, m, _ in rows)))
            for finite in (False, True):
                key = ('mixed' if mixed else 'uniform')+('_finite' if finite else '_awgn')+'_steps'
                assert sum(f == finite and m == mixed for f, m, _ in rows)*3 == p[key]
    assert len(set(sample_indices(17, 16, 0, 42))) == 16


@pytest.fixture
def branch(content):
    base, geom, f, q = content
    cfg = replace(base.layer_config, spatial_variant='split')
    torch.manual_seed(42)
    a = LayeredAttributeCodec(base.semantic, cfg)
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    b = LayeredAttributeCodec(base.semantic, replace(cfg, learned_q1_direction=True))
    assert torch.equal(rng, torch.get_rng_state())
    assert LayerConfig(**b.layer_config.to_dict()) == b.layer_config
    assert a.layer_config.to_dict() == b.layer_config.receiver_config()
    for k, v in a.state_dict().items():
        assert torch.equal(b.state_dict()[k], v)
    with pytest.raises(ValueError):
        replace(b.layer_config, directional_protection=True)
    b.set_scene_geometry(geom)
    activate(b)
    configure_stage(b, 1, 1.e-4)
    q = q.clamp_max(1)
    data = masked_batch(b, f, q, local_response=True)
    return b, geom, data, q


def test_direction_energy_gradients_and_no_receiver_dependency(branch):
    model, geom, data, q = branch
    f, y = data[..., :59], data[..., 59:187]
    model.train()
    pred, _, wire = model.forward_cached(f, y, q, 10.)
    z, sent = wire['unprotected'], wire['transmitted']
    torch.testing.assert_close(z.square().sum(-1), sent.square().sum(-1), atol=1e-6, rtol=2e-6)
    assert not sent[q == 0].any()
    assert not torch.equal(z, sent)
    u = wire['direction_basis']
    torch.testing.assert_close(u.transpose(-1, -2) @ u, torch.eye(4).expand(2, 8, 4, 4),
                               atol=2.e-6, rtol=2.e-6)
    head = model.direction_sender
    wire['wire_loss'].backward()
    assert all(p.grad is None for p in head.parameters())
    assert any(p.grad is not None for p in model.wire_repair.parameters())
    pred.square().sum().backward()
    for module in (head.output, head.strength, head.channel_hidden[0], head.attributes[0],
                   head.edges[0], model.encoders[0], model.decoders[0]):
        assert any(p.grad is not None and p.grad.norm() > 0. for p in module.parameters())
    assert all(p.grad is None for p in model.semantic.parameters())
    model.eval()
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    args = (wire['received'].detach(), wire['scales'].detach(), q, xyz, 10.)
    original = model.receive(*args)[0]
    with torch.no_grad():
        head.output.weight.zero_()
        head.strength.bias.fill_(3.)
    torch.testing.assert_close(original, model.receive(*args)[0], rtol=0, atol=0)
    configure_stage(model, 2, 1.e-4)
    assert not any(p.requires_grad for p in head.parameters())


def test_gain_and_xyz_replay_against_full_delivery():
    torch.set_num_threads(1)
    torch.manual_seed(15)
    geo = OnlineGeometry().eval().requires_grad_(False)
    geo.gain_normalizer = GainNormalizer(torch.tensor([.1, .2, .3]), torch.tensor([.8, .9, .7]))
    geom = Geometry([-8., -4., -6.], [12., 10., 14.], 16)
    counts = np.array([211, 177, 206, 191, 75, 203])
    mask = (torch.arange(256)[None] < torch.tensor(counts)[:, None]).long()
    grid = np.random.default_rng(8).integers(0, 65536, size=(mask.numel(), 3))
    source = Source('test', torch.zeros(len(grid), 59), grid, geom, 3, {}, None)
    delivery = coordinate_draw(geo, source, mask, 23000)
    for k in (.6, 1.4):
        scales = torch.full((len(counts), 1), k, requires_grad=True)
        recovered = gain_channel(geo, scales, delivery.gain_noise, delivery.power)
        with torch.no_grad():
            actual = geo(grid[mask.bool().flatten().numpy()]/65535., counts, geom,
                         scales, 10., 23000, gain_counts=np.ones(len(counts), dtype=np.int64))
        torch.testing.assert_close(delivery.unit[mask.bool()], actual.unit, rtol=0, atol=3.e-5)
        torch.testing.assert_close(recovered, actual.gains, rtol=2.e-5, atol=1.e-6)
        assert delivery.fields == actual.fields and delivery.power == pytest.approx(actual.power)
        recovered.sum().backward()
        assert scales.grad.isfinite().all() and scales.grad.norm() > 0


def fake_link(geom, data, q):
    rx = Geometry(geom.lower-.01, geom.span+.03, 16)
    live = torch.arange(q.shape[1])[None] < q.sum(1, keepdim=True)
    coords = pack_rows((1-data[..., :3]), q.bool(), live)
    draw = Delivery(q, coords, rx, torch.randn(3, len(q), 4)*.22, .1, 42, {})
    geo = OnlineGeometry().eval().requires_grad_(False)
    scene = SimpleNamespace(geometry=geom, cameras=[SimpleNamespace(camera_center=torch.tensor([0., 0., 3.]))])
    return SimpleNamespace(model=geo, get=lambda *a: draw), draw, scene


def test_missing_points_and_finite_path(branch):
    model, geom, data, q = branch
    bank, draw, scene = fake_link(geom, data, q)
    model.eval()
    _, (pred, _, wire), world = channel_forward(model, bank.model, scene, data, draw, finite=True, mixed=True)
    live = torch.arange(q.shape[1])[None] < q.sum(1, keepdim=True)
    torch.testing.assert_close(world, draw.frame.denormalize(draw.unit[live]))
    assert 'wire_loss' not in wire
    assert not pred[q == 0].any()
    assert not torch.allclose(pred[q > 0][:, :3], data[q > 0][:, :3])
    pred[..., 3:].square().sum().backward()
    assert model.direction_sender.strength.weight.grad.norm() > 0


@pytest.mark.parametrize('mixed', [False, True])
def test_bootstrap_update_with_response_and_wire_probes(branch, mixed):
    from gaussian_jscc.data import to_raw
    from gaussian_jscc.q1_direction_training import update
    model, geom, data, q = branch
    if not mixed:
        q = torch.ones_like(q)
    bank, draw, scene = fake_link(geom, data, q)
    bank.seed = 1234
    scene.record = {'blocks_per_batch': len(q)}
    args = dry('direction')[0]
    opt = configure_stage(model, 1, 1.e-4)
    model.wire_weight = .01
    scales = fit_loss_scales([to_raw(data[..., :59].flatten(0, 1), geom, model)])
    start = model.direction_sender.output.weight.detach().clone()
    stats = update(model, opt, scene, data, bank, scene.cameras, scales, args, 'bootstrap', 1,
                   (False, mixed, 0))
    for key in ('direction_grad', 'gain_grad', 'wire_to_main_grad_ratio', 'response_latent_grad_norm'):
        assert stats[key] > 0
    assert not torch.equal(start, model.direction_sender.output.weight)


def test_render_replay_reaches_sender_and_matches_full_autograd(branch):
    model, geom, data, q = branch
    bank, draw, scene = fake_link(geom, data, q)
    args = dry('direction')[0]
    args.render_blocks = 1
    model.wire_weight = .01
    model.train()
    from gaussian_jscc.data import to_raw
    scales = fit_loss_scales([to_raw(data[..., :59].flatten(0, 1), geom, model)])

    class Task:
        def backward_scene(self, points):
            loss = points[:, 3:6].square().mean()
            loss.backward()
            return loss.detach()

    rng = torch.get_rng_state()
    _, stats, _ = render_step(model, scene, data, bank, scene.cameras, scales, args, 1, False, True, 0, Task())
    assert stats['render_direction_grad'] > 0 and stats['render_gain_grad'] > 0
    assert 0 < stats['transferred'] < 1 and stats['power_error'] < 2.e-6
    assert 0 < stats['boost_1'] < 1 and 'boost_1_loss' not in stats
    before = model.direction_sender.output.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(rng)
    from gaussian_jscc.q1_direction_training import objective
    parts = [objective(model, bank, scene, data[i:i+1], draw.select([i]), scene.cameras, scales,
                       args, finite=False, mixed=True, response_seed=args.seed+900001,
                       centers=scene.cameras[0].camera_center[None]) for i in range(len(data))]
    value = torch.cat([x[0] for x in parts])[:, 3:6].square().mean()
    value = value + sum(x[1]*len(x[0]) for x in parts)/int(q.sum())
    value.backward()
    torch.testing.assert_close(model.direction_sender.output.weight.grad, before, atol=1e-5, rtol=5e-5)


def test_paired_statistics():
    metrics = summarize([[[[.01, .1], [.1, 1.]]], [[[.01, .1], [.1, 1.]]]])
    assert metrics['source']['finite'] == pytest.approx(20.)
    assert metrics['photo']['gap'] == pytest.approx(10.)
    row = dict(scene='x', layout='q1', split='test', views=['x'], draws=[2, 3], fields={}, uses=8, **metrics)
    assert compare(dict(x=row), dict(x=row))['x']['source']['gap'] == 0.
    with pytest.raises(ValueError):
        compare(dict(x=row), dict(x=dict(row, uses=9)))


def test_paired_report_requires_common_initialization_and_draws(tmp_path):
    results = {}
    for arm, offset in (('control', 0.), ('direction', .25)):
        folder = tmp_path/arm
        folder.mkdir()
        plan = dry(arm)[-1]
        plan['common_init'] = 'shared'
        plan['settings']['manifest'] = str(folder/'scenes.json')
        experiment.write(folder/'plan.json', plan)
        quality = dict(finite=28., awgn=26.+offset, gap=2.-offset)
        results[arm] = dict(truck=dict(scene='truck', layout='q1', split='test', views=['a'],
                                       draws=[10], fields=dict(attributes=8), uses=8,
                                       source=quality, photo=quality))
        experiment.write(folder/'complete.json', dict(results=results[arm]))
    experiment.paired_report(tmp_path)
    delta = experiment.read(tmp_path/'paired.json')['delta']['truck']['source']
    assert delta == dict(finite=0., awgn=.25, gap=-.25)
    results['direction']['truck']['draws'] = [11]
    with pytest.raises(ValueError, match='对照条件'):
        compare(results['control'], results['direction'])
    experiment.write(folder/'plan.json', dict(plan, common_init='different'))
    with pytest.raises(ValueError, match='初始化'):
        experiment.paired_report(tmp_path)
