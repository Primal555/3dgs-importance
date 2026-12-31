from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.attribute_context_layout import masked_batch, scene_layout
from gaussian_jscc.conditional_delivery_experiment import (
    VERSION, PairedCodec, checkpoint, clip_separately, geometry_diagnostics, make_optimizer, upgrade, verify_noise,
)
from gaussian_jscc.conditional_render import retained_source
from gaussian_jscc.data import to_raw
from gaussian_jscc.prefix_feedback import Visit, step_gradients
from gaussian_jscc.progressive_allocation_codec import allocation_endpoint
from gaussian_jscc.progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, state_digest
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_spatial_content import activate, content
from test_wire_prefix_repair import forward, pair


def test_noise_pairing_preserves_batch_boundaries():
    z = torch.zeros(19, 256, 96)
    g = torch.Generator().manual_seed(1042)
    expected = LayeredAttributeCodec.transmit(z, 10., chunks=(16, 3), generator=g)
    end = g.get_state()
    g.manual_seed(1042)
    assert torch.equal(z, PairedCodec.transmit(z, 10., generator=g, noiseless=True))
    actual = PairedCodec.transmit(z, 10., chunks=(16, 3), generator=g)
    assert torch.equal(expected, actual)
    assert torch.equal(end, g.get_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='需要 CUDA 设备')
def test_noise_and_dropout_match_a4000():
    device = torch.device('cuda', torch.cuda.current_device())
    state = torch.cuda.get_rng_state(device)
    assert set(verify_noise(device)) == {'1042', '1000045'}
    assert torch.equal(state, torch.cuda.get_rng_state(device))


@pytest.fixture
def delivery(content):
    base, geom, f, q = content
    old = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split')).eval()
    activate(old)
    old.set_scene_geometry(geom)
    start = torch.get_rng_state()
    model = upgrade(old)
    assert torch.equal(torch.get_rng_state(), start)
    model.set_scene_geometry(geom)
    return old, model, geom, f, q


def test_geometry_split_is_paired_and_serializable(delivery):
    old, shared, geom, f, q = delivery
    before = torch.get_rng_state()
    split = upgrade(old, separate_geometry_tiers=True)
    split.set_scene_geometry(geom)
    assert torch.equal(before, torch.get_rng_state())
    assert 'separate_geometry_tiers' not in shared.layer_config.to_dict()
    assert LayerConfig(**split.layer_config.to_dict()) == split.layer_config
    with pytest.raises(ValueError):
        replace(old.layer_config, separate_geometry_tiers=True)
    state = split.state_dict()
    for k, value in shared.state_dict().items():
        assert torch.equal(value, state[k]), k
    assert all(v == 0 for v in geometry_diagnostics(split)['geometry_q2_q3_l2'].values())
    for labels in [torch.full_like(q, 2), torch.full_like(q, 3), q]:
        for finite in [True, False]:
            a, b = forward(shared, f, labels, finite), forward(split, f, labels, finite)
            assert torch.equal(a[0], b[0])
            assert torch.equal(a[2]['received'], b[2]['received'])


def test_geometry_split_independent_adam_state(delivery):
    old, _, _, _, _ = delivery
    model = upgrade(old, separate_geometry_tiers=True)
    opt = make_optimizer(model, 1.e-4)
    decoder = model.delivery_decoder
    geo = decoder.branches['geometry']
    for a, b in ((geo.condition[1], geo.condition[2]),
                 (geo.readout[1].weight, geo.readout[2].weight),
                 (geo.readout[1].bias, geo.readout[2].bias)):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    for tier in ('mixed', 2, 3, 1):
        opt.zero_grad(set_to_none=True)
        decoder.select(tier)
        snapshots = [x.detach().clone() for x in geo.condition]
        for i in range(3):
            for param in (geo.condition[i], *geo.readout[i].parameters()):
                assert param.requires_grad == (tier in ('mixed', i+1))
                if param.requires_grad:
                    param.grad = torch.ones_like(param)*(1 if i == 1 else -1)
        opt.step()
        for j, p in enumerate(geo.condition):
            assert torch.equal(snapshots[j], p) == (tier not in ('mixed',j+1))
    for i in range(3):
        assert opt.state[geo.readout[i].weight]['step'].item() == 2
    assert min(geometry_diagnostics(model)['geometry_q2_q3_l2'].values()) > 0


@pytest.mark.parametrize('finite', [True, False])
def test_original_outputs_and_standalone_receiver(delivery, tmp_path, finite):
    old, model, geom, f, q = delivery
    assert 'conditional_decoder' not in old.layer_config.to_dict()
    assert LayerConfig(**model.layer_config.to_dict()) == model.layer_config
    for labels in (q, torch.ones_like(q), torch.full_like(q, 3)):
        a = forward(old, f, labels, finite)
        b = forward(model, f, labels, finite)
        assert torch.equal(a[0], b[0])
        assert torch.equal(a[2]['transmitted'], b[2]['transmitted'])
    with torch.no_grad():
        model.delivery_decoder.branches['dc'].readout[1].bias.fill_(.13)
        model.delivery_decoder.coverage.network[-1].bias.fill_(.2)
    assert not torch.equal(forward(old, f, q, finite)[0], forward(model, f, q, finite)[0])
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)], geometry=geom,
                            name='fixture', raw=f.reshape(-1, 59))
    data = masked_batch(model, f, q)
    path = tmp_path/'packet'
    size, _ = export_packet(model, scene, [data], [q], 10., 42, path, noiseless=finite)
    assert size['payload_complex_symbols'] == int(torch.tensor([0, 8, 24, 48])[q].sum())
    expected, _ = decode_cached(model, scene, [data], [q], 10., 42, noiseless=finite)
    torch.testing.assert_close(receive_packet(model, path), expected)


def test_padding_and_retained_rows(delivery):
    _, model, geom, f, q = delivery
    ids = torch.arange(q.numel()).flip(0).view_as(q)
    ids[-1, -3:] = -1
    raw = to_raw(f[ids >= 0], geom, model)
    scene = SimpleNamespace(geometry=geom, groups=[f], group_ids=[ids], raw=raw)
    full, = scene_layout(scene, 3, 42, retain_all=True)
    kept, = scene_layout(scene, 3, 42)
    assert torch.equal(full > 0, ids >= 0)
    assert torch.equal(kept[kept > 0], full[kept > 0])
    torch.testing.assert_close(retained_source(scene, [q], 'cpu'), to_raw(f[q > 0], geom, model))


def test_joint_endpoint_requires_completed_test(delivery, tmp_path, monkeypatch):
    _, model, _, _, _ = delivery
    monkeypatch.setattr('gaussian_jscc.displacement_evaluation.BLOCK', model.cfg.block_size)
    endpoint = tmp_path/'checkpoints'
    endpoint.mkdir()
    rt = SimpleNamespace(model=model, out=tmp_path)
    slot = dict(arm=model.semantic.arm, config=model.cfg.to_dict(),
                state_sha256=state_digest(model.semantic.state_dict()))
    records = {'truck': {'points': 16}}
    plan = dict(semantic_slot=slot, channel=model.layer_config.to_dict(), version=VERSION,
                total_updates=1800, settings=dict(snr=10., seed=42, ssim_weight=1/3), scene_records=records)
    opt = make_optimizer(model, 1.e-4)
    checkpoint(rt, plan, 72, opt)
    checkpoint(rt, plan, 1800, opt)
    with pytest.raises(ValueError):
        allocation_endpoint(endpoint/'step_000072.pt', records, 'cpu')
    (tmp_path/'complete.json').write_text(json.dumps(dict(step=1800, version=VERSION, codec_id=model.identity())))
    report = tmp_path/'evaluation/test/truck'
    report.mkdir(parents=True)
    result = dict(scope='validation', codec_id=model.identity(), rows=[dict(layer=3, path='awgn')])
    (report/'summary.json').write_text(json.dumps(result))
    with pytest.raises(ValueError):
        allocation_endpoint(endpoint/'latest.pt', records, 'cpu')
    result['scope'] = 'test'
    (report/'summary.json').write_text(json.dumps(result))
    restored, meta = allocation_endpoint(endpoint/'latest.pt', records, 'cpu')
    assert restored.identity() == model.identity() and meta['through'] == 3


@pytest.mark.parametrize('finite', [True, False])
@pytest.mark.parametrize('spatial', [True, False])
def test_isolated_coverage_and_batching(delivery, finite, spatial):
    _, model, geom, f, _ = delivery
    opt = make_optimizer(model, 1.e-4)
    teacher = deepcopy(model.semantic).requires_grad_(False).eval()
    batches = [f, f[:1], f.flip(1)]
    raw = to_raw(torch.cat(batches).flatten(0, 1), geom, model)
    cams = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(geometry=geom, groups=batches,
        group_ids=[torch.arange(a.shape[0]*a.shape[1]).reshape(a.shape[:2]) for a in batches],
        raw=raw, cameras=cams, reference=Reference(raw), degree=3, white_background=False)
    cache = entry.cache_scene(model, scene, local_response=True)
    cache['resident_batches'] = cache['training_batches']
    scales = entry.fit_loss_scales([raw])
    args = SimpleNamespace(seed=42, snr=10., attribute_weight=.02, latent_weight=1.,
                           local_response_weight=.1, ssim_weight=1/3, surface_consistency=True)
    cal = {str(i): dict(surface_weight=.1, weight=.04*i) for i in range(1, 4)}

    def run(groups, target, layout='mixed', sparse_seed=None):
        torch.manual_seed(268)
        scene.reference = Reference(target)
        visit = Visit('joint', layout, finite, 3 if layout == 'mixed' else layout, 0, 0)
        def layouts(scene, cap, seed, *, retain_all=False):
            return scene_layout(scene, cap, seed if retain_all or sparse_seed is None else sparse_seed,
                                retain_all=retain_all)
        with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render), \
                patch('gaussian_jscc.prefix_feedback.scene_layout', side_effect=layouts):
            _, stats = step_gradients(model, teacher, scene, cache, cams, args, scales, cal, visit,
                                      2, dict(mixed=groups, clean=groups, coverage=groups, q1=groups), False,
                                      spatial_mixed=spatial)
        main, coverage = clip_separately(model, .001)
        assert main > 0 and (coverage > 0) == (layout == 'mixed')
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        assert all(g.isfinite().all() for g in grads.values())
        assert not any(k.startswith('semantic.') for k in grads)
        return grads, stats

    a, first = run(1, raw)
    state = torch.get_rng_state()
    b, _ = run(2, raw)
    assert torch.equal(state, torch.get_rng_state())
    if spatial:
        assert first['retained_gaussians'] == len(raw) > first['coverage_stats']['retained_gaussians']
        assert all(k.startswith(('attribute_context.', 'delivery_decoder.coverage.')) for k in a)
        for side in ('sender', 'receiver'):
            assert any(f'.{side}.' in k and g.norm() > 0 for k, g in a.items())
    else:
        assert first['full_before_mse'] == pytest.approx(first['full_after_mse'])
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], atol=2.e-6, rtol=2.e-5)
    shifted = raw.clone()
    shifted[:, 11:14] += 2
    c, second = run(1, raw, sparse_seed=768) if spatial else run(1, shifted)
    assert first['transport_render'] == second['transport_render']
    assert first['coverage_render'] != second['coverage_render']
    changed = [k for k in a if not torch.equal(a[k], c[k])]
    assert changed and all(k.startswith('delivery_decoder.coverage.') for k in changed)
    opt.step()
    frozen = model.delivery_decoder.branches['dc'].readout[1].bias
    snapshot = frozen.clone()
    grads, _ = run(1, raw, 1)
    assert not any(k.startswith('delivery_decoder.coverage.') for k in grads)
    assert frozen.grad is None
    opt.step()
    assert torch.equal(snapshot, frozen)
    for k, value in teacher.state_dict().items():
        assert torch.equal(value, model.semantic.state_dict()[k])
    if spatial:
        # 单档刚更新过编码器，混档步也不能通过 Adam 的历史动量改写它。
        before = state_digest(model.encoders.state_dict())
        run(2, raw)
        opt.step()
        assert before == state_digest(model.encoders.state_dict())
