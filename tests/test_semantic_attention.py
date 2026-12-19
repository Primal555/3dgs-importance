from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import semantic_attribute_experiment as entry
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.modular_config import ModularCodecConfig
from gaussian_jscc.pointnet_context import NeighborhoodAttention, SpatialPointContext
from gaussian_jscc.progressive_attribute_channel import (LayerConfig, LayeredAttributeCodec, THREE_RATES,
                                                         load_semantic_slot, state_digest)
from gaussian_jscc.semantic_attribute_codec import (PRIVATE_ONLY, SemanticAttributeCodec,
                                                    render_geometry_batches)
from test_semantic_attribute_controls import (build_fixture, cameras, config, model_data, options,
                                              synthetic_render)


@pytest.fixture
def attention():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    original, _, geometry, features, active = model_data(PRIVATE_ONLY)
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    cfg = replace(config(), context_attention=True)
    model = SemanticAttributeCodec(PRIVATE_ONLY, cfg)
    assert torch.equal(torch.get_rng_state(), rng)
    model.set_scene_geometry(geometry)
    return model, original, geometry, features, active


def test_shared_initialization_and_checkpoint_identity(attention):
    model, original, _, _, _ = attention
    assert 'context_attention' not in original.cfg.to_dict()
    assert model.cfg.to_dict() == dict(original.cfg.to_dict(), context_attention=True)
    assert ModularCodecConfig.from_dict(model.cfg.to_dict()) == model.cfg
    with pytest.raises(ValueError):
        replace(model.cfg, context_variant='baseline')
    current = model.state_dict()
    for k, v in original.named_parameters():
        assert torch.equal(current[k], v)
    assert sum(isinstance(m, NeighborhoodAttention) for m in model.modules()) == 16


def test_variable_neighborhood_and_interpolation_prior():
    torch.set_num_threads(1)
    pool = NeighborhoodAttention(4, 2)
    up = NeighborhoodAttention(4, 2, propagation=True)
    src = torch.tensor([[[1., 2., 4., -2.], [2., 1., -3., 2.], [100., 100., 100., 100.]]])
    ids = torch.tensor([[[0, 1, 2], [0, 2, 1], [2, 0, 1]]])
    prior = torch.tensor([[[.75, .25, 0.], [1., 0., 0.], [0., 0., 0.]]])
    edges = src[0, ids]
    y = up(up.project(src, src), ids, prior > 0, edges, prior=prior)
    torch.testing.assert_close(y, (edges * prior[..., None]).sum(2))
    with torch.no_grad():
        pool.query.weight.zero_()
        pool.position.weight.zero_()
        pool.position.weight[:, 0] = torch.tensor([10., -10.])
    offsets = torch.zeros_like(edges)
    offsets[:, 0, :2, 0] = torch.tensor([1., -1.])
    v = pool(pool.project(src, src), ids, prior > 0, edges, offsets=offsets)
    torch.testing.assert_close(v[0, 0], torch.tensor([1., 2., -3., 2.]))
    assert torch.equal(v[0, 1], src[0, 0]) and not v[0, 2].any()


def test_deleted_points_and_empty_blocks(attention):
    model, _, geometry, f, active = attention
    active[0, 2:] = False
    active[1] = False
    f[0, 0, :3] = f[0, 1, :3]
    altered = f.clone()
    altered[~active] = 1.e4
    expected = model(f, active)
    torch.testing.assert_close(model(altered, active)[..., 3:], expected[..., 3:])
    assert torch.isfinite(expected).all() and not expected[~active].any()
    expected.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    net = SpatialPointContext(model.cfg)
    net.set_scene_geometry(geometry)
    h = torch.randn(2, 8, 16)
    active[0, 1] = False
    torch.testing.assert_close(net(h, f[..., :3], active)[0, :1], net(h[:, :1], f[:, :1, :3], active[:, :1])[0])


def test_replay_recomputes_feature_scores_and_gradients(attention):
    model, _, _, f, active = attention
    scene = SimpleNamespace(groups=[f])
    cached = render_geometry_batches(model, scene, model)['batch_forward']
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    first = model.semantic_encoder.spatial_context.sa1
    for i in range(3):
        if i == 2:
            active[0, 3] = False
        optimizer.zero_grad(set_to_none=True)
        expected = model(f, active)
        expected.square().sum().backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters()}
        optimizer.zero_grad(set_to_none=True)
        with patch.object(first, 'geometry', wraps=first.geometry) as build:
            actual = cached(f, active, 0)
        assert build.call_count == (0 if i == 1 else 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().sum().backward()
        for k, p in model.named_parameters():
            torch.testing.assert_close(p.grad, grads[k], rtol=0, atol=0)
        for m in model.modules():
            if isinstance(m, NeighborhoodAttention):
                assert m.query.weight.grad.abs().sum() > 0
                if i > 0:
                    assert m.key.weight.grad.abs().sum() > 0
        optimizer.step()


def test_semantic_training_resume_and_channel_loading(tmp_path):
    torch.set_num_threads(1)
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render), \
         patch('gaussian_jscc.rendering.load_cameras', side_effect=cameras), \
         patch.object(entry, 'diagnostic_plots'), patch.object(entry, 'write_plots'):
        source, held = build_fixture(tmp_path)
        base = options(source, held, tmp_path/'baseline', PRIVATE_ONLY)
        entry.main(base)
        args = options(source, held, tmp_path/'new', PRIVATE_ONLY)
        args.attention_reference = base.out
        args.seed += 1
        with pytest.raises(ValueError):
            entry.prepare(args)
        args.seed -= 1
        entry.main(args)
        args.out = str(tmp_path/'resumed')
        entry.main(args, max_updates=3)
        args.resume = True
        entry.main(args)
    saved = []
    for name in ('new', 'resumed'):
        folder = tmp_path/name/PRIVATE_ONLY
        rows = [json.loads(line) for line in (folder/'metrics/loss.jsonl').read_text().splitlines()]
        assert len(rows) == 4 and len(rows[-1]['attention_grad_norm']) == 16
        model, record = load_semantic_slot(folder/'checkpoints/final.pt')
        saved.append(record)
        assert model.cfg.context_attention
        channel = LayeredAttributeCodec(model, LayerConfig(rates=THREE_RATES, hidden=16,
                                                          attribute_context=True, wire_repair=True))
        assert channel.cfg.context_attention and not channel.layer_config.spatial_content
    assert state_digest(saved[0]['model']) == state_digest(saved[1]['model'])
    assert saved[0]['progress'] == saved[1]['progress']


def test_paired_check_verifies_both_semantic_states(attention, monkeypatch):
    model, original, _, _, _ = attention
    def trial(semantic):
        cfg = LayerConfig(rates=THREE_RATES, wire_repair=True, attribute_context=True)
        state = semantic.state_dict()
        slot = dict(config=semantic.cfg.to_dict(), sha256='file', state_sha256=state_digest(state))
        plan = dict(channel=cfg.to_dict(), settings={'snr': 10.}, selected_scenes=[],
                    scene_records={}, semantic_slot=slot)
        return dict(state={'semantic.'+k: v for k, v in state.items()}, plan=plan)
    a, b = trial(original), trial(model)
    monkeypatch.setattr(paired, 'load', lambda x: x)
    monkeypatch.setattr(paired, 'restore_context', lambda x, *args, **kwargs: x)
    assert paired.channel_pair(a, b, {}, 'cpu')['spatial'] is b
    b['plan']['channel']['spatial_content'] = True
    with pytest.raises(ValueError):
        paired.channel_pair(a, b, {}, 'cpu')
    del b['plan']['channel']['spatial_content']
    a['state']['semantic.attr_mean'].zero_()
    with pytest.raises(ValueError):
        paired.channel_pair(a, b, {}, 'cpu')
