from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.attribute_neighborhood import Neighborhood, neighborhood, received_context
from gaussian_jscc.context_wire_calibration import BlockReplay
from gaussian_jscc.data import to_raw
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage, frozen_digest
from gaussian_jscc.progressive_attribute_evaluation import assess, decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.tier_messages import MODE, TierMessages
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_wire_prefix_repair import pair, forward


@pytest.fixture
def grouped(pair):
    old, _, geometry, f, q = pair
    torch.manual_seed(42)
    model = LayeredAttributeCodec(old.semantic, replace(old.layer_config, spatial_content=True, message_mode=MODE))
    model.set_scene_geometry(geometry)
    return model.eval(), geometry, f, q


@torch.no_grad()
def activate(model):
    for module in model.modules():
        if isinstance(module, TierMessages):
            for group in module.groups:
                for band in group.bands:
                    band.output.weight.normal_(std=.04)
    for m in list(model.encoders) + list(model.decoders):
        for exchange in m.exchange:
            exchange.fuse[-1].weight.normal_(std=.06)


def test_identity_at_initialization(grouped):
    model, geom, f, q = grouped
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    base = LayeredAttributeCodec(model.semantic, replace(model.layer_config, message_mode='scalar12'))
    base.eval().set_scene_geometry(geom)
    assert torch.equal(torch.get_rng_state(), rng)
    for clean in (False, True):
        expected, actual = forward(base, f, q, clean), forward(model, f, q, clean)
        for k in ('transmitted', 'scales', 'received', 'restored'):
            assert torch.equal(expected[2][k], actual[2][k])
        assert torch.equal(expected[1], actual[1])


@pytest.mark.parametrize('tier', [1, 2, 3])
def test_learn_bands(grouped, tier):
    model, _, f, q = grouped
    opt = configure_stage(model, tier, 1.e-4)
    frozen = frozen_digest(model)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        forward(model, f, q.clamp_max(tier))[1].square().sum().backward()
        layer = model.attribute_context[tier-1]
        for branch, count in [(layer.sender, max(1, tier-1)), (layer.receiver, tier)]:
            assert branch.levels == count
            for group in branch.groups:
                for band in group.bands:
                    assert (band.output.weight.grad.unflatten(1, (4, 8)).abs().sum((0, 2)) > 0).all()
                    if step:
                        assert band.value.weight.grad.abs().sum() > 0
                        assert band.gate.weight.grad.abs().sum() > 0
                if step:
                    assert group.match.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        opt.step()
    assert frozen == frozen_digest(model)


@torch.no_grad()
def test_distinct_donor_sets_and_increment_values():
    # q1 的 A 可读 q3 的 B、q2 的 C、q1 的 D。手算三段平均值，验证没有跨段稀释。
    module = TierMessages(3)
    for p in module.parameters():
        p.zero_()
    for band in module.groups[0].bands:
        band.value.weight[0, 0] = 1.
        band.output.weight[0, 0] = 2.  # 门控初始 0.5
    q = torch.tensor([[1, 3, 2, 1, 0]])
    ids = torch.tensor([[[1, 2, 3, 4]]]).expand(1, 5, 4)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    valid[0, 0, :3] = True
    graph = Neighborhood(ids, valid, torch.zeros(1, 5, 4, 5))
    states = torch.zeros(3, 1, 5, 128)
    states[:, 0, :, 0] = torch.tensor([[0, 1, 2, 3, 999], [0, 11, 22, 999, 999], [0, 111, 999, 999, 999]])
    parts = []
    result = module(states, q, graph, .2, parts=parts)
    assert [float(x[0, 0, 0]) for x in parts] == [2., 15., 100.]
    assert result[0, 0, 0] == 117 and not result[0, 1:].any()
    # 只将 A 从 B 读取的档位限制在 q1。其他点与 B 自己的恢复不变。
    donors = torch.ones_like(ids)
    donors[0, 0, 1] = 2
    limited = module(states, q, graph, .2, donor_tiers=donors)
    assert limited[0, 0, 0] == 22
    states[:] = states[:1].clone()
    assert module(states, q, graph, .2)[0, 0, 0] == 2


@torch.no_grad()
def test_mixed_inheritance_and_last_layer_shortcut(grouped):
    model, geom, f, q = grouped
    activate(model)
    q = q.clone()
    q[1].clamp_max_(2)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    graph = neighborhood(model.neighbor, xyz, q > 0)
    states = [torch.randn(*q.shape, 128)]
    for level in (2, 3):
        states.append(states[-1] + torch.randn_like(states[-1])*(q >= level)[..., None])
    for mask in [graph.valid, torch.zeros_like(graph.valid)]:
        graph = replace(graph, valid=mask)
        for layout in [q, (q > 0).long()*3]:
            args = (model.attribute_context, states, layout, graph, .2)
            parts, trace = [], []
            fast = received_context(*args, parts=parts)
            regular = received_context(*args, prefix_trace=trace)
            torch.testing.assert_close(fast, regular)
            torch.testing.assert_close(fast, states[-1]+sum(parts))
            if torch.equal(layout, q):
                # 第二个块的最高档为 q2，第三段到达时原修正必须原样继承。
                assert torch.equal(fast[1], trace[1][0][1])
                assert not parts[2][1].any()
            if not mask.any():
                assert torch.equal(fast, states[-1])


@pytest.mark.parametrize('clean', [False, True])
@torch.no_grad()
def test_actual_prefix_and_packet(grouped, clean, tmp_path):
    model, geom, f, q = grouped
    activate(model)
    data = masked_batch(model, f, q)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    z, gains = model.encode(data[..., 59:], q, 10., xyz=xyz)
    for i in [1, 2]:
        prefix, scale = model.encode(data[..., 59:], q.clamp_max(i), 10., xyz=xyz)
        assert torch.equal(prefix, z[..., :model.prefix_widths[i]])
        assert torch.equal(gains[:, :i], scale)
    changed = f.clone()
    changed[q == 0] = 1.e4
    torch.testing.assert_close(forward(model, f, q, clean)[1], forward(model, changed, q, clean)[1])
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)],
                            geometry=geom, name='fixture', raw=f.reshape(-1, 59))
    folder = tmp_path/'packet'
    size, _ = export_packet(model, scene, [data], [q], 10., 42, folder, noiseless=clean)
    assert size['payload_complex_symbols'] == int(torch.tensor([0, 8, 24, 48])[q].sum())
    base = []
    raw, diag = decode_cached(model, scene, [data], [q], 10., 42, noiseless=clean, base_rows=base)
    torch.testing.assert_close(receive_packet(model, folder), raw)
    assert base[0].shape == raw.shape
    stats = diag['receiver_message_latent_mse']
    assert sum(v['points'] for v in stats.values()) == (q > 0).sum()
    for key, total in [('full', 'latent_mse'), ('without_all', 'pre_spatial_latent_mse')]:
        error = sum(v[key]*v['points'] for v in stats.values())/int((q > 0).sum())
        assert error == pytest.approx(diag[total], rel=1.e-5)
    if not clean:
        rx = model.transmit(z, 10.)
        replay = BlockReplay(model, rx, gains, q, xyz, .05**.5)
        y, _ = model.receive(rx, gains, q, xyz, 10.)
        torch.testing.assert_close(replay.decode(2, (1., 1.)), model.semantic.decode(y, q > 0, xyz))


def test_mixed_training_probe_and_render_readout(grouped, tmp_path):
    model, geom, f, q = grouped
    activate(model)
    raw = to_raw(f.flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(name='fixture', geometry=geom, groups=[f],
        group_ids=[torch.arange(q.numel()).reshape_as(q)], raw=raw, degree=3,
        white_background=False, cameras=views, val_cameras=views, reference=Reference(raw),
        record={'blocks_per_batch': 2})
    args = entry.parser().parse_args(['--out', 'unused', '--views-per-step', '2', '--trials', '1',
        '--message-mode', MODE, '--spatial-content', '--record-symbol-diagnostics', '--local-response-weight', '.1'])
    scales = entry.fit_loss_scales([raw])
    cache = entry.cache_scene(model, scene, local_response=True)
    opt = configure_stage(model, 3, 1e-4)
    model.wire_weight = .001
    state = torch.get_rng_state()
    gradients = []
    for mode in (MODE, 'scalar12'):
        torch.set_rng_state(state)
        opt.zero_grad(set_to_none=True)
        args.message_mode = mode
        _, row = entry.train_update(model, scene, cache, dict(phase='bootstrap', stage=3), 1,
                                   views, scales, args, 0, global_step=5, mixed=True)
        if mode == MODE:
            assert row['wire_to_main_grad_ratio'] > 0
        gradients.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
    assert torch.equal(*gradients)
    args.message_mode = MODE
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        opt.zero_grad(set_to_none=True)
        loss, _ = entry.train_update(model, scene, cache, dict(phase='render', stage=3), 1,
                                     views, scales, args, 0, global_step=5, mixed=True)
        assert loss.isfinite()
        rows = assess(model, scene, cache['batches'], args, tmp_path,
                      scope='validation', layers=['mixed'], mixed_cap=3)
    for r in rows:
        assert r['packet_max_error'] < 2.e-5
        assert 'photo_psnr' in r['without_receiver_enhancement_messages']
        assert 'low_base' in r['attribute_context_readouts']['q3_from_lower']
        assert 'high_base' in r['attribute_context_readouts']['q1_from_higher']


def test_plan_and_compatible_pairing(monkeypatch):
    cli = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
           '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
           '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150').split()
    def make(extra):
        plan = entry.prepare(entry.parser().parse_args(cli + extra))[-1]
        plan.update(selected_scenes=[], scene_records={})
        return dict(plan=plan, state={'semantic.x': torch.ones(1)})
    monkeypatch.setattr(paired, 'load', lambda x: x)
    monkeypatch.setattr(paired, 'restore_context', lambda x, *args, **kwargs: x)
    flags = ['--spatial-content', '--message-mode', MODE]
    new = make(flags)
    assert new['plan']['total_updates'] == 57366
    for extra in ([], ['--spatial-content']):
        assert paired.channel_pair(make(extra), new, {}, 'cpu')['spatial'] is new
    with pytest.raises(ValueError):
        make(flags[1:])
    with pytest.raises(ValueError):
        make(flags + ['--spatial-prefix-from', 'unexpected.pt'])
    with pytest.raises(ValueError):
        paired.channel_pair(make(['--message-mode', 'scalar32']), new, {}, 'cpu')
