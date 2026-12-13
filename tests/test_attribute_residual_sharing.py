import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc.attribute_neighborhood import Neighborhood
from gaussian_jscc.attribute_residual_sharing import ARMS, SharingCodec, recipient_edges
from gaussian_jscc.attribute_sharing_experiment import prepare_work, update, restore, weights, train
from gaussian_jscc.attribute_sharing_evaluation import (pair_layouts, compare_layouts, evaluate,
                                                         delivery_summary, interventions)
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, THREE_RATES
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_experiment import cache_scene
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY, fit_loss_scales
from test_semantic_attribute_controls import Reference, cameras, model_data, synthetic_render


@pytest.fixture
def case():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    sem, raw, geom, f, active = model_data(PRIVATE_ONLY)
    base = SharingCodec(sem, LayerConfig(rates=THREE_RATES, hidden=16, wire_repair=True,
                                       attribute_context=True, neighbors=8))
    base.set_scene_geometry(geom)
    with torch.no_grad():
        for layer in base.attribute_context:
            for module in (layer.sender, layer.receiver):
                for group in module.groups:
                    group.output.weight.normal_(std=.1)
    arms = dict(hold=copy.deepcopy(base).attach('hold'), control=base.attach('control'))
    arms['residual'] = copy.deepcopy(arms['control'])
    arms['residual'].arm = 'residual'
    train = cameras('', split='train')
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(16).view_as(active)], raw=raw,
        geometry=geom, cameras=train, val_cameras=train, test_cameras=[], name='unit',
        reference=Reference(raw), blocks=list(f), record={'blocks_per_batch': 2}, degree=3, white_background=False)
    settings = SimpleNamespace(snr=10., local_response_weight=.1, latent_weight=1., attribute_weight=.02,
                               ssim_weight=1/3, seed=42, trials=4)
    return arms, scene, settings


def enable(model):
    with torch.no_grad():
        model.tx.update[-1].weight.normal_(std=.09)
        for head in model.rx.outputs:
            head[-1].weight.normal_(std=.04)


@torch.no_grad()
def test_reverse_edges_and_residual_visibility(case):
    arms, _, _ = case
    model = arms['control']
    enable(model)
    q = torch.tensor([[1, 2, 1, 0, 2]])
    # A0 只能看 B1，B1 自己只看 A2，A2 没有可读的 B。
    ids = torch.tensor([[[1], [2], [0], [1], [0]]])
    graph = Neighborhood(ids, torch.ones_like(ids).bool(), torch.zeros(1, 5, 1, 5))
    assert recipient_edges(q, graph).flatten().tolist() == [True, False, False, False, False]
    y, prev, raw = torch.randn(1, 5, 128), torch.randn(1, 5, 128), torch.randn(1, 5, 32)
    def send(source, visible):
        return model.tx(raw, source, prev, q, graph, 10., residual=visible)
    other = y.clone()
    other[0, 0] += 2
    assert torch.equal(send(y, False), send(other, False))
    assert (send(y, True) != send(other, True)).any(-1).tolist() == [[False, True, False, False, False]]
    other[0, 0] = y[0, 0]
    other[0, 2:4] += 5
    assert torch.equal(send(y, True), send(other, True))
    yhat = model.rx(prev, raw, torch.ones(1), q, graph, .2)
    assert yhat.any(-1).tolist() == [[True, False, False, False, False]]


@pytest.mark.parametrize('clean', (True, False))
@torch.no_grad()
def test_zero_start_and_exact_prefix(case, clean):
    arms, scene, _ = case
    f = scene.groups[0]
    q = torch.tensor([[1, 2, 1, 0, 2, 1, 1, 2], [1, 2, 1, 2, 1, 1, 0, 2]])
    m = arms['hold']
    xyz = delivered_positions(f[..., :3], q, m.cfg)
    y = m.semantic.encode(f, q > 0)
    z, g = m.encode(y, q, 10., xyz=xyz)
    r = m.transmit(z, 10., noiseless=clean)
    noise = 0. if clean else .05
    old = LayeredAttributeCodec.receive(m, r, g, q, xyz, 10., noise_variance=noise)[0]
    prefix = m.receive(r[..., :16], g[:, :1], q.clamp_max(1), xyz, 10., noise_variance=noise)[0]
    expected = torch.where((q == 1)[..., None], prefix, old)
    for arm, model in arms.items():
        new, scale = model.encode(y, q, 10., xyz=xyz)
        assert torch.equal(z, new) and torch.equal(g, scale)
        assert torch.equal(model.receive(r, g, q, xyz, 10., noise_variance=noise)[0], expected)
        if arm == 'hold':
            continue
        enable(model)
        new, scale = model.encode(y, q, 10., xyz=xyz)
        assert torch.equal(new[..., :16], z[..., :16]) and torch.equal(scale[:, :1], g[:, :1])
        assert not torch.equal(new[..., 16:], z[..., 16:])
        assert new.square().sum() <= model.symbol_mask(q, new.shape[-1]).sum()/2
        for i in (1, 2):
            tiers = torch.full_like(q, i)
            plain, gains = m.encode(y, tiers, 10., xyz=xyz)
            other, scales = model.encode(y, tiers, 10., xyz=xyz)
            assert torch.equal(plain, other) and torch.equal(gains, scales)
            assert torch.equal(m.receive(plain, gains, tiers, xyz, 10.)[0],
                               model.receive(other, scales, tiers, xyz, 10.)[0])


@pytest.mark.parametrize('phase', ('bootstrap', 'render'))
@pytest.mark.parametrize('clean', (True, False))
def test_gradient_replay_and_frozen_backbone(case, phase, clean):
    arms, scene, s = case
    work = prepare_work(arms['hold'], scene, phase, 1, 1, 124, 45)
    outcomes = []
    for name in ARMS[1:]:
        model = arms[name]
        with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
            result = update(model, scene, work, phase, scene.cameras, clean, 345, fit_loss_scales([scene.raw]), s)
        outcomes.append(result['loss'])
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        for branch in (model.tx, model.rx):
            assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                       for p in branch.parameters())
    assert outcomes[0] == outcomes[1]


@torch.no_grad()
def test_packet_and_degradation_comparison(case, tmp_path):
    arms, scene, s = case
    model = arms['residual']
    enable(model)
    layouts, a, b = pair_layouts(model, scene)
    assert a.any() and a.sum() == b.sum() and not (a & b).any()
    cached = cache_scene(model, scene)['batches']
    for name, tiers in layouts.items():
        q = tiers[0].flatten()
        assert (q[a] == int(name[1])).all() and (q[b] == int(name[3])).all()
        others = ~(a | b)
        assert torch.equal(q[others], layouts['A1B2'][0].flatten()[others])
        path = tmp_path/name
        measured, cost = export_packet(model, scene, cached, tiers, 10., 42, path)
        assert measured['payload_complex_symbols'] == int(torch.tensor(THREE_RATES)[q].sum())
        assert cost['total_channel_uses'] == cost['side_channel_uses'] + measured['payload_complex_symbols']
        expected, _ = decode_cached(model, scene, cached, tiers, 10., 42)
        torch.testing.assert_close(receive_packet(model, path), expected)
        with pytest.raises(ValueError):
            receive_packet(arms['control'], path)
    saved = copy.deepcopy(weights(arms))
    before = model.identity()
    enable(model)
    restore(arms, saved)
    assert model.identity() == before
    with patch('gaussian_jscc.attribute_sharing_evaluation.measure',
               side_effect=lambda raw, *_: {'photo_psnr': float(raw.mean())}):
        evaluate(arms, scene, s, tmp_path/'val', validation=True)
    assert (tmp_path/'val/unit/A1B2/finite_noiseless_0.json').is_file()
    patches = interventions(torch.zeros_like(scene.raw), torch.ones_like(scene.raw), a, b)
    assert torch.equal(patches['A_only'][:, 0].bool(), a)
    assert torch.equal(patches['B_only'][:, 0].bool(), b)
    assert compare_layouts(dict(A1B1=20, A1B2=24, A2B1=23, A2B2=25))['drop_cost_reduction'] == 2
    result = delivery_summary([dict(status='failed', total_channel_uses=600)])
    assert result['uses_per_attempt'] == [600] and not result['success_rate'] and result['conditional'] is None


def test_low_point_gradient_reaches_sender_through_suffix(case):
    arms, scene, settings = case
    model = arms['residual']
    enable(model)
    f = scene.groups[0]
    q = torch.tensor([[1, 2, 1, 0, 2, 1, 1, 2], [1, 2, 1, 2, 1, 1, 0, 2]])
    y = model.semantic.encode(f, q > 0)
    _, restored, _ = model.forward_cached(f, y, q, settings.snr, generator=torch.Generator())
    (restored[q == 1]-y[q == 1]).square().mean().backward()
    assert model.tx.update[-1].weight.grad.abs().sum() > 0
    assert all(block.value.weight.grad.abs().sum() > 0 for block in model.tx.messages)


def test_paired_resume_exactly_restores_inputs_and_adam(case, tmp_path):
    models, scene, settings = case
    scene.record['train_view_names'] = [c.image_name for c in scene.cameras]
    settings.views_per_step = 2
    parent = {'render_stability': {'render_parameter_grad_limit': 24.}}
    plan = dict(schedule=[dict(level=2, phase='bootstrap', steps=4, clean=1, lr=1e-3)])
    scales = fit_loss_scales([scene.raw])
    interrupt = copy.deepcopy(models)
    from gaussian_jscc import attribute_sharing_experiment as experiment
    with patch.object(experiment, 'evaluate'):
        train(models, [scene], settings, scales, parent, plan, tmp_path, False)
        other = tmp_path/'interrupted'
        other.mkdir()
        call = experiment.prepare_work
        def stop(*args):
            if args[3] == 3:
                raise InterruptedError
            return call(*args)
        with patch.object(experiment, 'prepare_work', side_effect=stop), pytest.raises(InterruptedError):
            train(interrupt, [scene], settings, scales, parent, plan, other, False)
        train(interrupt, [scene], settings, scales, parent, plan, other, True)
        assert len((other/'loss.jsonl').read_text().splitlines()) == 4
        for arm in ARMS:
            assert models[arm].identity() == interrupt[arm].identity()
