from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as train
from gaussian_jscc.attribute_neighborhood import neighborhood
from gaussian_jscc.context_wire_calibration import Transmission
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage, frozen_digest
from gaussian_jscc.spatial_reconstruction_evaluation import PairedPaths, verify_pair
from gaussian_jscc.surface_geometry import surface_features, surface_errors
from test_cooperative_link import build
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_spatial_content import content, activate
from test_wire_prefix_repair import pair, forward
from test_wire_recalibration import plan


def plane_fixture(model, kind='plane'):
    axis = torch.linspace(.1, .9, 3)
    xyz = torch.cat((torch.cartesian_prod(axis, axis), torch.zeros(9, 1)), 1)[None]
    live = torch.ones(xyz.shape[:2], dtype=torch.bool)
    if kind == 'line':
        xyz[..., 1] = 0
    elif kind == 'sparse':
        live[:, 2:] = False
    elif kind == 'coincident':
        xyz.zero_()
    return xyz, live, neighborhood(model.neighbor, xyz, live)


@pytest.mark.parametrize('kind', ['plane', 'line', 'coincident', 'sparse'])
def test_geometry_coverage_and_empty_edges(content, kind):
    model = content[0]
    xyz, live, graph = plane_fixture(model, kind)
    edges = surface_features(graph)
    assert torch.isfinite(edges).all() and not edges[~graph.valid].any()
    target = torch.zeros(int(live.sum()), 59)
    target[:, 7] = 1
    target[:, 4:7] = torch.tensor([-3., -2., -4.])
    world = xyz * model.neighbor.scene_span
    if kind == 'plane':
        assert (graph.planes.confidence > 0).all()
        torch.testing.assert_close(graph.planes.normal[..., 2].abs(), torch.ones_like(xyz[..., 0]))
        graph.planes.normal[:, ::2].neg_()
        graph.surface_edges = None
        torch.testing.assert_close(surface_features(graph), edges)
    else:
        assert not graph.planes.confidence.any()
    flipped = target.clone()
    flipped[:, 7] = -1
    a, b, mass = surface_errors(flipped, target, graph, live, world)
    assert a == b == 0
    for k in [4, 6]:
        pred = target.clone()
        pred[:, k] += .45
        pred.requires_grad_()
        a, b, _ = surface_errors(pred, target, graph, live, world)
        (a+b).backward()
        assert torch.isfinite(pred.grad).all()
        if kind == 'plane':
            assert mass > 0 and pred.grad[:, k].abs().sum() > 0
            assert (a > 0 and b == 0) if k == 4 else (b > 0 and a == 0)
        else:
            assert mass == 0 and a == b == 0 and not pred.grad.any()


def surface_model(content):
    old, geom, *_ = content
    torch.manual_seed(42)
    model = LayeredAttributeCodec(old.semantic, replace(old.layer_config, spatial_variant='surface'))
    model.set_scene_geometry(geom)
    return model.eval()


@pytest.mark.parametrize('tier', [1, 2])
def test_surface_attention_same_start_and_frozen_prefix(content, tier):
    old, _, f, q = content
    rng = torch.get_rng_state()
    model = surface_model(content)
    assert torch.equal(rng, torch.get_rng_state())
    for name, w in old.state_dict().items():
        assert torch.equal(w, model.state_dict()[name])
    for clean in (False, True):
        a, b = forward(old, f, q, clean), forward(model, f, q, clean)
        assert torch.equal(a[0], b[0]) and torch.equal(a[2]['transmitted'], b[2]['transmitted'])
    activate(model)
    opt = configure_stage(model, tier, 1.e-4)
    before = frozen_digest(model)
    _, yh, _ = forward(model, f, q.clamp_max(tier))
    yh.square().sum().backward()
    for side in (model.encoders, model.decoders):
        for block in side[tier-1].exchange:
            grad = block.surface_bias[-1].weight.grad
            assert grad.isfinite().all() and grad.norm() > 0
    opt.step()
    assert frozen_digest(model) == before
    edited = f.clone()
    edited[q == 0] = 100
    a, b = forward(model, f, q, True), forward(model, edited, q, True)
    torch.testing.assert_close(a[0][q > 0], b[0][q > 0])


@pytest.mark.parametrize('loss', [False, True])
def test_two_tiers_and_pairing(content, loss):
    old = content[0]
    extra = ['--surface-consistency'] if loss else ['--spatial-variant', 'surface']
    trial = plan(*extra, '--through-tier', '2')
    base = dict(plan=plan(), state=old.state_dict())
    assert verify_pair(base, dict(base, plan=trial)) == ('surface_loss' if loss else 'surface')
    assert trial['schedule'] == base['plan']['schedule'][:4]
    assert trial['total_updates'] == 38244
    with pytest.raises(ValueError):
        plan('--surface-consistency', '--spatial-variant', 'surface')
    with pytest.raises(ValueError):
        verify_pair(base, dict(base, plan=plan('--through-tier', '2')))


@pytest.mark.parametrize('tier,loss,split', [(1, True, False), (2, True, False), (2, False, False),
                                            (1, True, True), (2, True, True), (3, True, True)])
def test_train_replay_and_calibration(content, tier, loss, split):
    old, geom, f, q = content
    model = old if loss else surface_model(content)
    if split:
        model = LayeredAttributeCodec(old.semantic, replace(old.layer_config, spatial_variant='split'))
        model.set_scene_geometry(geom)
    activate(model)
    raw = to_raw(f.flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(name='fixture', geometry=geom, groups=[f],
        group_ids=[torch.arange(q.numel()).reshape_as(q)], raw=raw, degree=3,
        white_background=False, cameras=views, reference=Reference(raw), record={'blocks_per_batch': 2})
    extra = ['--surface-consistency'] if loss else ['--spatial-variant', 'surface']
    if split:
        extra += ['--spatial-variant', 'split']
    args = train.parser().parse_args(['--out', 'unused', '--views-per-step', '2', '--spatial-content',
                                     '--local-response-weight', '.1', *extra])
    cache = train.cache_scene(model, scene, local_response=True)
    scales = train.fit_loss_scales([raw])
    opt = configure_stage(model, tier, 1.e-4)
    before = frozen_digest(model)
    model.wire_weight = model.surface_weight = 0.
    state = torch.get_rng_state()
    inputs = (model, [scene], {scene.name: cache}, tier, scales)
    cal = train.calibrate_wire_weight(*inputs, args)
    assert torch.equal(state, torch.get_rng_state())
    if loss:
        args.surface_consistency = False
        assert train.calibrate_wire_weight(*inputs, args)['weight'] == cal['weight']
        args.surface_consistency = True
        model.surface_weight = cal['surface_weight']
        assert model.surface_weight > 0
    model.wire_weight = cal['weight']
    for phase in ('bootstrap', 'render'):
        for mixed in (False, True):
            opt.zero_grad(set_to_none=True)
            with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
                value, metrics = train.train_update(model, scene, cache, dict(phase=phase, stage=tier),
                    1, views, scales, args, 0, global_step=1, mixed=mixed, noiseless=mixed)
            assert value.isfinite()
            assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
            if loss and not mixed:
                assert metrics['surface_gradient_ratio'] > 0.
            if phase == 'render' and not mixed:
                planes = cache['surface_planes'][0]['planes']
            opt.step()
    assert planes is cache['surface_planes'][0]['planes']
    assert before == frozen_digest(model)


@torch.no_grad()
def test_surface_paired_packet_and_diagnostics():
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.random.default_rng(38).permutation(len(scene.raw))
    scene.degree, scene.record = 3, {'white_background': False}
    orig = endpoints['native']
    q = torch.randint(0, 3, (len(scene.raw),))
    specs = [SimpleNamespace(draw=k*8192) for k in range(4)]
    probe = PairedPaths(scene, specs, True, surface_views=[(None, None, None)])
    for variant in ('base', 'surface'):
        cfg = replace(orig.layer_config, spatial_content=True, spatial_variant=variant)
        model = LayeredAttributeCodec(orig.semantic, cfg).eval()
        activate(model)
        tx = Transmission(model, scene, q, 1, 2)
        obs = tx.draw(model, specs[0].draw)
        assert obs.attribute_uses == int(torch.tensor([0, 8, 24])[q].sum())
        xyz = torch.tensor(obs.points, dtype=torch.float32)
        if variant == 'surface':
            xyz = xyz + torch.randn_like(xyz)*.01
        rx = SimpleNamespace(frame=torch.cat([scene.geom.lower, scene.geom.span]), power=.098,
                             unit=xyz, gains=obs.gains)
        with patch('gaussian_jscc.spatial_noise_path_experiment.render',
                   side_effect=lambda x, *args: x[:, 11:14].mean(0)):
            probe(model, tx, obs, rx)
        row = probe.diagnostics['surface']
        assert row['coverage_error'] > 0 and row['thickness_error'] > 0
        assert sum(row[k+'_mass'] for k in ('aligned', 'cross', 'uncertain')) == pytest.approx(1.)
        assert (row['attention_tv'] == 0) == (variant == 'base')
        assert probe.diagnostics['perturbation']['popular']['points'] > 0
