from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.context_wire_calibration import BlockReplay
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import (
    LayeredAttributeCodec, LayerConfig, configure_stage, frozen_digest,
)
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.spatial_prefix_evaluation import METRICS, summarize
from test_wire_prefix_repair import pair, forward


@pytest.fixture
def spatial(pair):
    base, _, geom, f, q = pair
    with torch.no_grad():
        for layer in base.attribute_context:
            for branch in (layer.sender, layer.receiver):
                for group in branch.groups:
                    group.output.weight.normal_(std=.1)
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_prefix=True))
    model.load_state_dict(base.state_dict(), strict=True)
    model.set_scene_geometry(geom)
    return base, model.eval(), geom, f, q


@pytest.mark.parametrize('clean', [False, True])
def test_completed_prefix_on_both_sides_and_packet(spatial, tmp_path, clean):
    base, model, geom, f, q = spatial
    assert 'spatial_prefix' not in base.layer_config.to_dict()
    assert model.identity() != base.identity()
    assert LayerConfig(**model.layer_config.to_dict()) == model.layer_config
    q1 = q.clamp_max(1)
    for a, b in zip(forward(base, f, q1, clean)[:2], forward(model, f, q1, clean)[:2]):
        assert torch.equal(a, b)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    data = masked_batch(model, f, q)
    y = data[..., 59:]
    calls = []
    def record(module, args):
        calls.append(args[0][..., -128:].detach())
    hooks = [d.register_forward_pre_hook(record) for d in model.decoders[1:]]
    z, gains = model.encode(y, q, 10., xyz=xyz)
    sender = calls.pop()
    assert not calls
    rx = z if clean else model.transmit(z, 10., generator=torch.Generator().manual_seed(13))
    trace = []
    variance = 0. if clean else .05
    result, _ = model.receive(rx, gains, q, xyz, 10., noise_variance=variance, prefix_trace=trace)
    for hook in hooks:
        hook.remove()
    assert len(trace) == 3 and len(calls) == 2
    for tier in (1, 2):
        partial = q.clamp_max(tier)
        end = model.prefix_widths[tier]
        prefix, scales = model.encode(y, partial, 10., xyz=xyz)
        torch.testing.assert_close(z[..., :end], prefix)
        assert torch.equal(scales, gains[:, :tier])
        restored, core = model.receive(rx[..., :end], scales, partial, xyz, 10., noise_variance=variance)
        torch.testing.assert_close(trace[tier-1][0], restored)
        torch.testing.assert_close(calls[tier-1], restored)
        assert not torch.allclose(restored, core)
        if tier == 1:
            clean_prefix, _ = model.receive(prefix, scales, partial, xyz, 10., noise_variance=0.)
            torch.testing.assert_close(sender, clean_prefix)
    assert not result[q == 0].any()
    if not clean:
        replay = BlockReplay(model, rx, gains, q, xyz, variance**.5)
        for factors in [(1., 1.), (0., 0.)]:
            model.wire_repair.disabled_tiers = () if factors[0] else (2,)
            direct, _ = model.receive(rx, gains, q, xyz, 10., noise_variance=variance)
            torch.testing.assert_close(replay.decode(2, factors), model.semantic.decode(direct, q > 0, xyz))
        model.wire_repair.disabled_tiers = ()
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)], geometry=geom,
                            name='fixture', raw=f.reshape(-1, 59))
    path = tmp_path/'packet'
    counts, _ = export_packet(model, scene, [data], [q], 10., 42, path, noiseless=clean)
    assert counts['payload_complex_symbols'] == int(torch.tensor(model.layer_config.rates)[q].sum())
    expected, metrics = decode_cached(model, scene, [data], [q], 10., 42, noiseless=clean)
    assert metrics['pre_spatial_latent_mse'] > 0
    torch.testing.assert_close(receive_packet(model, path), expected)
    with pytest.raises(ValueError, match='identity'):
        receive_packet(base, path)


def test_arrival_and_freeze(spatial):
    _, model, _, f, q = spatial
    q[1] = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0])
    changed = f.clone()
    changed[q == 0] = 1.e4
    torch.testing.assert_close(forward(model, f, q)[1], forward(model, changed, q)[1])
    # 另一个块升档时，整个低档块必须保持原样。
    torch.testing.assert_close(forward(model, f, q)[1][1], forward(model, f, q.clamp_max(1))[1][1])
    for tier in (2, 3):
        optimizer = configure_stage(model, tier, 1.e-4)
        frozen = frozen_digest(model)
        model.train()
        _, value, info = forward(model, f, q.clamp_max(tier))
        assert 'wire_loss' in info
        value[0, 0].square().sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum() for p in model.encoders[tier-1].parameters())
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        optimizer.step()
        assert frozen_digest(model) == frozen


def test_q1_fork_is_exact(spatial, tmp_path):
    base, model, _, _, _ = spatial
    path = tmp_path/'layer_01.pt'
    args = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
            '--stable-context-render --train-scenes truck playroom bonsai --hidden 16 '
            '--bootstrap-steps 12000 --bootstrap-finite-steps 2400 --render-steps 750 '
            '--render-finite-steps 150').split()
    parser = entry.parser()
    fork = ['--spatial-prefix-from', str(path)]
    parent = entry.prepare(parser.parse_args(args))[-1]
    plan = entry.prepare(parser.parse_args(args + fork))[-1]
    for p, codec in [(parent, base), (plan, model)]:
        p.update(channel=codec.layer_config.to_dict(), selected_scenes=[], scene_records={})
    assert plan['initialization']['remaining_steps'] == 38244
    progress = dict(phase_index=1, phase_step=1122, step=19122, cycles={}, wire_calibration={'1': {}})
    entry.save(path, base, None, progress, parent, {})
    saved = entry.fork_q1(model, path, plan)
    assert saved['progress']['phase_index'] == 2 and saved['progress']['phase_step'] == 0
    assert all(torch.equal(model.state_dict()[k], v) for k, v in base.state_dict().items())
    with pytest.raises(ValueError):
        entry.fork_q1(model, path, dict(plan, objective='changed'))
    for extra in (['--repaired-prefix'], ['--through-tier', '1'], ['--separate-repairs-from', str(path)]):
        with pytest.raises(ValueError):
            entry.prepare(parser.parse_args(args + fork + extra))


def test_paired_summary_separates_compression_and_noise():
    def scores(finite, noisy):
        return dict(finite_attribute=dict.fromkeys(METRICS, finite), awgn=dict.fromkeys(METRICS, noisy))
    rows = [dict(baseline=scores(2., 4.), spatial=scores(1., x), fields={'attributes': 24}, uses=24)
            for x in (2., 2.5, 3.)]
    result = summarize(rows)
    assert result['baseline']['noise_mse']['source_mse'] == 2.
    assert result['paired_change']['noise_mse']['photo_mse'] == -.5
    assert result['uses'] == 24 and result['trials'] == 3
