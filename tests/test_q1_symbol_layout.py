from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import q1_symbol_layout as layout
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import (
    LayerConfig, LayeredAttributeCodec, configure_stage, frozen_digest)
from gaussian_jscc.q1_direction_link import cache_graph, channel_forward
from gaussian_jscc.q1_direction_training import update
from gaussian_jscc.semantic_attribute_codec import fit_loss_scales
from test_q1_direction_jscc import branch, dry, fake_link
from test_spatial_content import activate, content
from test_wire_prefix_repair import pair


@pytest.mark.parametrize('arm', layout.ARMS)
def test_layout_energy_and_schedule(arm):
    a, _, _, plan = dry(arm)
    orig = dry('control')[3]
    assert plan['schedule'] == orig['schedule'] and plan['total_updates'] == 19122
    assert plan['channel'] == dict(orig['channel'], q1_layout=arm)
    cfg = LayerConfig(**plan['channel'])
    assert cfg.receiver_config() == orig['channel']
    with pytest.raises(ValueError):
        replace(cfg, learned_q1_direction=True)
    x = torch.randn(4, 17, 16, requires_grad=True)
    keep = torch.arange(17)[None] < torch.tensor([0, 1, 13, 17])[:, None]
    z = x.masked_fill(~keep[..., None], 0.)
    y = layout.organize(x, keep, arm, 1.)
    assert not y[~keep].any()
    total = z.square().sum((1, 2))
    torch.testing.assert_close(y.square().sum((1, 2)), total)
    metrics = layout.energy_stats(y[keep], keep.nonzero()[:, 0])
    assert sum(metrics['symbol_percent']) == pytest.approx(100.)
    if arm == 'ordered':
        torch.testing.assert_close(y.unflatten(-1, (4, 4)).square().sum((1, 3)),
                                   total[:, None]*torch.tensor(layout.SHARES))
        torch.testing.assert_close(layout.organize(x, keep, arm, 0.), z)
        assert [layout.ramp(k) for k in (0, 4800, 9600, 14400, 19122)] == [0, 0, .5, 1, 1]
    else:
        torch.testing.assert_close(y.square().sum(-1), keep*(total/keep.sum(1).clamp_min(1))[:, None])
        assert metrics['within_block_radius_cv'] < 1.e-6
    y[..., 0].sum().backward()
    assert torch.isfinite(x.grad).all() and not x.grad[~keep].any()
    empty = z.detach().clone()
    empty[..., 4:8] = 0.
    torch.testing.assert_close(layout.organize(empty, keep, arm, 1.).square().sum((1, 2)),
                               empty.square().sum((1, 2)))


def test_measured_chunk_sizes_respect_headroom_and_caps():
    opt = SimpleNamespace(render_blocks=144, eval_blocks=896)
    assert layout.chunks(13470, opt) == (144, 896)
    assert layout.chunks(7900, opt) == (64, 496)


def test_prefix_is_nested_across_complete_blocks():
    x = torch.ones(3, 5, 16)
    masks = torch.stack([layout.prefix_observation(x, k) for k in (1, 2, 3)])
    for k in range(3):
        for i in range(3):
            cut = 4*((k+i) % 3+1)
            assert masks[k, i, :, :cut].all() and not masks[k, i, :, cut:].any()


@pytest.mark.parametrize('arm', layout.ARMS)
@pytest.mark.parametrize('finite', (False, True))
def test_real_q1_graph_and_paired_prefix(branch, arm, finite):
    parent, geom, data, q = branch
    model = LayeredAttributeCodec(parent.semantic, replace(parent.layer_config,
                                  learned_q1_direction=False, q1_layout=arm))
    model.set_scene_geometry(geom)
    activate(model)
    opt = configure_stage(model, 1, 1.e-4)
    model.train()
    model.wire_weight = .01
    digest = frozen_digest(model)
    if arm == 'ordered':
        model.q1_power_progress.fill_(.7)
    assert digest == frozen_digest(model)
    bank, draw, scene = fake_link(geom, data, q)
    bank.seed = 1234
    scene.record = {'blocks_per_batch': len(q)}
    live = torch.arange(q.shape[1])[None] < q.sum(1, keepdim=True)
    model.set_scene_geometry(draw.frame)
    cached = replace(draw, rx_graph=cache_graph(model.neighbor, draw.unit, live, chunk=1))
    torch.manual_seed(77)
    a = channel_forward(model, bank.model, scene, data, draw, finite=finite, mixed=True)[1]
    rng = torch.get_rng_state()
    torch.manual_seed(77)
    b = channel_forward(model, bank.model, scene, data, cached.select(slice(None)), finite=finite, mixed=True,
                        prefix_visit=1 if arm == 'ordered' else None)[1]
    assert torch.equal(rng, torch.get_rng_state())
    for x, y in zip(a[:2], b[:2]):
        torch.testing.assert_close(x, y, rtol=2.e-5, atol=1.e-5)
    if not finite:
        torch.testing.assert_close(a[-1]['wire_loss'], b[-1]['wire_loss'])
    if arm == 'ordered':
        assert not torch.equal(b[1], b[-1]['prefix_reconstruction'][1])
    scales = fit_loss_scales([to_raw(data[..., :59].flatten(0, 1), geom, model)])
    stats = update(model, opt, scene, data, bank, scene.cameras, scales, dry(arm)[0], 'bootstrap', 1,
                   (finite, True, 0))
    assert stats['grad_norm'] > 0
    assert ('prefix_objective' in stats) == (arm == 'ordered')
    if arm == 'ordered' and not finite:
        assert stats['prefix_gradient_ratio'] > 0
    assert frozen_digest(model) == digest
