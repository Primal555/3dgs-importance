from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import (
    LayerConfig, LayeredAttributeCodec, THREE_RATES, configure_stage, frozen_digest,
)
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from gaussian_jscc.wire_prefix_audit import cases, decode, encode, summarize, verify
from test_semantic_attribute_controls import model_data


@pytest.fixture
def pair():
    torch.set_num_threads(1)
    torch.manual_seed(607)
    semantic, _, geom, f, _ = model_data(PRIVATE_ONLY)
    q = torch.tensor([[1, 2, 3, 0, 1, 2, 3, 1], [3, 2, 0, 0, 0, 0, 0, 0]])
    models = []
    for enabled in (False, True):
        torch.manual_seed(42)
        cfg = LayerConfig(rates=THREE_RATES, hidden=16, neighbors=8, wire_repair=True,
                          attribute_context=True, repaired_prefix=enabled)
        model = LayeredAttributeCodec(semantic, cfg)
        model.set_scene_geometry(geom)
        # 让修复量非零，以便检验前缀的实际作用。
        with torch.no_grad():
            for layer in model.wire_repair.layers:
                layer.own[-1].weight.normal_(std=.06)
                layer.context.readout[-1].weight.normal_(std=.04)
        models.append(model.eval())
    return *models, geom, f, q


def activate(model):
    with torch.no_grad():
        for layer in model.wire_repair.layers[1:]:
            layer.correction.normal_(std=.5)
            layer.context.correction.normal_(std=.3)


def forward(model, f, q, clean=False):
    data = masked_batch(model, f, q)
    return model.forward_cached(f, data[..., 59:], q, 10., noiseless=clean,
                                generator=torch.Generator().manual_seed(9))


def test_same_initialization_and_unchanged_wire_format(pair):
    old, model, _, f, q = pair
    assert 'repaired_prefix' not in old.layer_config.to_dict()
    assert LayerConfig(**model.layer_config.to_dict()) == model.layer_config
    assert old.identity() != model.identity()
    for name, value in old.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
    baseline = forward(old, f, q)
    torch.testing.assert_close(forward(model, f, q)[0], baseline[0], rtol=0, atol=0)
    activate(model)
    actual = forward(model, f, q)
    for k in ('scales', 'transmitted', 'received'):
        torch.testing.assert_close(actual[2][k], baseline[2][k], rtol=0, atol=0)
    for lo, hi in [(0, 16), (16, 48), (48, 96)]:
        assert torch.equal(actual[2]['restored'][..., lo:hi], baseline[2]['restored'][..., lo:hi]) == (lo == 0)
    torch.testing.assert_close(forward(model, f, q, True)[0], forward(old, f, q, True)[0], rtol=0, atol=0)


def test_causal_and_masked_prefix(pair):
    _, model, _, f, q = pair
    activate(model)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    info = forward(model, f, q)[2]
    def receive(z, tiers):
        details = {}
        model.receive(z, info['scales'][:, :int(tiers.max())], tiers, xyz, 10., wire_details=details)
        return details['restored']
    noisy = info['received']
    full = receive(noisy, q)
    poisoned = noisy.masked_fill(~model.symbol_mask(q, 96), float('nan'))
    torch.testing.assert_close(receive(poisoned, q), full)
    for tier, end in [(1, 16), (2, 48)]:
        torch.testing.assert_close(receive(noisy[..., :end], q.clamp_max(tier)), full[..., :end])
    wire = model.wire_repair
    wire.disabled_tiers = (1,)
    partial = receive(noisy, q)
    assert not torch.equal(full[..., 16:48], partial[..., 16:48])
    wire.disabled_tiers = (1, 2, 3)
    torch.testing.assert_close(receive(noisy, q), noisy.masked_fill(~model.symbol_mask(q, 96), 0.))
    model.train()
    with pytest.raises(ValueError):
        receive(noisy, q)


def test_donor_censor_hides_prefix_corrections(pair):
    _, model, _, f, q = pair
    activate(model)
    head = model.wire_repair.layers[2].context
    visible = model.symbol_mask(q.clamp_max(1), 96)
    prefix = torch.randn(*q.shape, 96)
    scales = torch.ones(len(f), 3)
    zero = torch.zeros_like(prefix[..., :48])
    hidden = zero.masked_fill(~visible[..., :48], 999.)
    torch.testing.assert_close(head.tokens(prefix, visible, scales, .2, zero),
                               head.tokens(prefix, visible, scales, .2, hidden))


@pytest.mark.parametrize('tier', [2, 3])
def test_receiver_only_auxiliary_and_frozen_stages(pair, tier):
    _, model, _, f, q = pair
    opt = configure_stage(model, tier, 1e-4)
    model.train()
    before = frozen_digest(model)
    output, latent, info = forward(model, f, q.clamp_max(tier))
    loss = info['wire_losses'][tier]
    loss.backward(retain_graph=True)
    head = model.wire_repair.layers[tier-1]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in (head.correction, head.context.correction))
    assert all(p.grad is None for p in model.encoders.parameters())
    (output.square().mean()+latent.square().mean()).backward()
    opt.step()
    assert frozen_digest(model) == before


def test_packet_and_paired_replay(pair, tmp_path):
    _, model, geom, f, q = pair
    activate(model)
    ids = torch.arange(q.numel()).view_as(q)
    scene = SimpleNamespace(geometry=geom, groups=[f], group_ids=[ids], name='fixture', raw=f.reshape(-1, 59))
    data = masked_batch(model, f, q)
    for clean in (False, True):
        path = tmp_path/str(clean)
        measured, _ = export_packet(model, scene, [data], [q], 10., 42, path, noiseless=clean)
        assert measured['payload_complex_symbols'] == int(torch.tensor(THREE_RATES)[q].sum())
        expected, _ = decode_cached(model, scene, [data], [q], 10., 42, noiseless=clean)
        torch.testing.assert_close(receive_packet(model, path), expected)
    packets = encode(model, scene, 10.)
    data = masked_batch(model, f, torch.ones_like(q))
    for tier in (1, 2, 3):
        layout = torch.full_like(q, tier)
        expected, _ = decode_cached(model, scene, [data], [layout], 10., 42)
        torch.testing.assert_close(decode(model, scene, packets, tier, 10., 42, (), True), expected)
        model.wire_repair.mode = 'raw'
        raw, _ = decode_cached(model, scene, [data], [layout], 10., 42)
        model.wire_repair.mode = 'full'
        torch.testing.assert_close(decode(model, scene, packets, tier, 10., 42, tuple(range(1, tier+1)), True), raw)
        assert model.wire_repair.disabled_tiers == () and model.wire_repair.repaired_prefix


def test_xyz_framing_matches_reference(tmp_path, monkeypatch):
    semantic = model_data(PRIVATE_ONLY)[0]
    folder = tmp_path/'source'
    folder.mkdir()
    checkpoint = folder/'final.pt'
    checkpoint.write_bytes(b'fixture')
    spec = dict(name='truck', role='train', source=str(folder), ply=str(checkpoint))
    held = dict(spec, name='drjohnson', role='heldout')
    record = dict(train_view_names=list(range(32)), validation_view_names=[32], test_view_names=[33])
    saved = dict(plan=dict(selected_scenes=[spec], heldout_scene=held),
                 scene_records=dict(truck=record, drjohnson=record))
    monkeypatch.setattr(entry, 'load_semantic_slot', lambda _: (semantic, saved))
    opts = ['--out', str(tmp_path/'run'), '--semantic-checkpoint', str(checkpoint),
            '--dry-run', '--three-tier-scratch', '--attribute-context', '--wire-repair',
            '--repaired-prefix', '--stable-context-render', '--train-scenes', 'truck']
    for extra, name, level in [([], 'morton_xor_lzma', 3), (['--xyz-compression', 'delta_zlib'], 'delta_zlib', 6)]:
        _, _, plan = entry.prepare(entry.parser().parse_args(opts+extra))
        cfg = plan['semantic_slot']['config']
        assert (cfg['position_compression'], cfg['position_compression_level']) == (name, level)


def test_inherit_completed_q1_only(pair, tmp_path):
    old, model, _, _, _ = pair
    path = tmp_path/'layer_01.pt'
    flags = ['--out', 'unused', '--dry-run', '--three-tier-scratch', '--attribute-context',
             '--wire-repair', '--stable-context-render', '--train-scenes', 'truck', 'playroom', 'bonsai',
             '--bootstrap-steps', '12000', '--bootstrap-finite-steps', '2400',
             '--render-steps', '750', '--render-finite-steps', '150', '--hidden', '16']
    parser = entry.parser()
    with pytest.raises(ValueError):
        entry.prepare(parser.parse_args(flags+['--repaired-prefix-from', str(path)]))
    parent = entry.prepare(parser.parse_args(flags))[-1]
    plan = entry.prepare(parser.parse_args(flags+['--repaired-prefix', '--repaired-prefix-from', str(path)]))[-1]
    for cfg, codec in ((parent, old), (plan, model)):
        cfg['channel'] = codec.layer_config.to_dict()
        cfg.update(selected_scenes=['truck', 'playroom', 'bonsai'], scene_records={})
    assert plan['initialization']['inherited_steps'] == 19122
    assert plan['initialization']['remaining_steps'] == 38244
    assert plan['total_updates'] == 57366
    activate(model)
    with torch.no_grad():
        next(old.encoders[0].parameters()).add_(.1)
    progress = dict(phase_index=1, phase_step=1122, step=19122, cycles={'2/truck': {'cursor': 0}},
                    evaluated=['q1'], frozen='q1', wire_calibration={'1': {'weight': .26}})
    entry.save(path, old, torch.optim.Adam(old.parameters()), progress, parent, {'x': 1.})
    rng = torch.get_rng_state()
    saved = entry.fork_q1(model, path, plan)
    assert saved['optimizer'] is None and torch.equal(saved['rng']['torch'], rng)
    assert saved['progress'] == dict(progress, phase_index=2, phase_step=0, frozen=None, evaluated=[])
    assert saved['loss_scales'] == {'x': 1.}
    assert all(torch.equal(model.state_dict()[k], v) for k, v in old.state_dict().items())
    new = [v for k, v in model.state_dict().items() if k not in old.state_dict()]
    assert len(new) == 4 and all(not torch.count_nonzero(t) for t in new)
    configure_stage(model, 2, 1e-4)
    assert model.wire_repair.layers[1].correction.requires_grad
    assert not any(p.requires_grad for p in model.wire_repair.layers[0].parameters())
    for change in (dict(step=19121), dict(wire_calibration={})):
        entry.save(path, old, None, dict(progress, **change), parent, {})
        with pytest.raises(ValueError):
            entry.fork_q1(model, path, plan)
    entry.save(path, old, None, progress, dict(parent, wire_repair={}), {})
    with pytest.raises(ValueError):
        entry.fork_q1(model, path, plan)


def test_plan_and_audit():
    args = entry.parser().parse_args(['--out', 'unused', '--dry-run', '--three-tier-scratch',
        '--attribute-context', '--wire-repair', '--repaired-prefix', '--stable-context-render',
        '--train-scenes', 'truck', 'playroom', 'bonsai', '--bootstrap-steps', '12000',
        '--bootstrap-finite-steps', '2400', '--render-steps', '750', '--render-finite-steps', '150'])
    _, _, plan = entry.prepare(args)
    assert plan['channel']['repaired_prefix'] and plan['total_updates'] == 57366
    args.cooperative_from = 'checkpoint.pt'
    with pytest.raises(ValueError):
        entry.prepare(args)
    masks = list(cases(3, True))
    assert len(masks) == 9 and masks[1] == ('001', (1, 2), True)
    scores = {key: dict.fromkeys(('source_psnr', 'photo_psnr', 'source_mse', 'photo_mse'), i)
              for i, (key, _, _) in enumerate(masks)}
    ref = dict(**scores['111'], wire_ablation={'raw': scores['000']})
    verify(scores, ref, 3)
    assert summarize([dict(scores=scores)], 3)['photo_psnr']['full_minus_disabled'] == [4, 2, 1]
    with pytest.raises(ValueError):
        verify(scores, dict(ref, photo_psnr=0), 3)
