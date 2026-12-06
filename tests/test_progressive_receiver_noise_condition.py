from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from comparison_baselines.side_information_accounting import side_information_cost
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import THREE_RATES, frozen_digest
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_joint import update
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.progressive_receiver_noise_condition import adapted_model, make_schedule, paired_wire_cost
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_progressive_attribute_channel import fixture
from test_semantic_attribute_controls import Reference, cameras, synthetic_render


def test_noise_level_at_receiver_preserves_symbols_prefix_and_wire(tmp_path):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    base, geom, src, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    models = [adapted_model(base, flag, 42) for flag in (False, True)]
    tiers = active.long()*3
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geom, name='test', groups=[src], group_ids=[ids])
    cache = [torch.cat((src, latent), -1)]
    original = base.encode(latent, tiers, 10.)
    starting = base.forward_cached(src, latent, tiers, 10., noiseless=True)[0]
    for model in models:
        model.set_scene_geometry(geom)
        adapter = model.decoders[2]
        assert all(name.startswith('decoders.2.correction.') for name, p in model.named_parameters()
                   if p.requires_grad)
        with pytest.raises(ValueError, match='local physical noise'):
            model.forward_cached(src, latent, tiers, 10., noiseless=True)
        digest = frozen_digest(model)
        with adapter.link('finite_noiseless', 10.):
            recovered = model.forward_cached(src, latent, tiers, 10., noiseless=True)[0]
        torch.testing.assert_close(recovered, starting, rtol=0, atol=0)
        # Set the adapter to a deterministic response to the last (sigma) input.
        with torch.no_grad():
            first, _, last = adapter.correction
            first.weight.zero_(); first.bias.zero_(); last.weight.zero_(); last.bias.zero_()
            first.weight[0, -1] = 1.
            last.weight[0, 0] = 1.
        for expected, actual in zip(original, model.encode(latent, tiers, 10.), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert frozen_digest(model) == digest
        prefix = active.long()*2
        reduced = model.forward_cached(src, latent, prefix, 10., noiseless=True)[0]
        torch.testing.assert_close(reduced, base.forward_cached(src, latent, prefix, 10., noiseless=True)[0],
                                   atol=0, rtol=0)
    for path in ('finite_noiseless', 'awgn'):
        packets, outputs = [], []
        for i, model in enumerate(models):
            with model.decoders[2].link(path, 10.):
                folder = tmp_path/f'{i}-{path}'
                export_packet(model, scene, cache, [tiers], 10., 1042, folder, noiseless=path=='finite_noiseless')
                expected, _ = decode_cached(model, scene, cache, [tiers], 10., 1042, noiseless=path=='finite_noiseless')
                actual = receive_packet(model, folder)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                outputs.append(actual)
                packets.append(folder)
        for key in ('received.npy','scales.bin','xyz.bin'):
            assert (packets[0]/key).read_bytes() == (packets[1]/key).read_bytes()
        if path == 'awgn':
            torch.testing.assert_close(*outputs, atol=0, rtol=0)
        else:
            assert not torch.equal(*outputs)


def test_training_conditions_advance_per_scene():
    history = [dict(scene=('a','b')[i % 2], views=[str(i)], reference_update=i+1) for i in range(250)]
    schedule = make_schedule(history, 2, 250, 42)
    for name in ('a','b'):
        paths = [row['path'] for row in schedule if row['scene'] == name]
        assert paths == ['finite_noiseless','awgn']*62+['finite_noiseless']
    assert len({r['seed'] for r in schedule}) == 250
    assert [r['views'] for r in schedule] == [r['views'] for r in history]


def test_model_id_can_cross_an_ldpc_metadata_frame_boundary():
    rows = []
    for metadata_bytes in (460, 461):  # Plus the 48-byte header, each codeword carries 508 bytes.
        measured = dict(payload_complex_symbols=96, xyz_bytes=30, scale_stream_bytes=20,
                        metadata_bytes=metadata_bytes)
        accounting = side_information_cost(measured)
        actual = dict(status='failed', total_channel_uses=accounting['total_channel_uses'],
                      streams={name: {'source_sha256':name} for name in ('xyz.bin', 'scales.bin')})
        rows.append(dict(path='awgn', trial=2, packet_measured=measured, accounting=accounting, actual_delivery=actual))
    audit = paired_wire_cost(*rows)
    assert audit['constant']['metadata_codewords'] == 1
    assert audit['measured']['metadata_codewords'] == 2
    assert audit['change_channel_uses'] == 1536
    rows[1]['actual_delivery']['streams']['scales.bin']['source_sha256'] = 'another file'
    with pytest.raises(ValueError, match='sender file bytes'):
        paired_wire_cost(*rows)


def test_paired_global_render_step_trains_only_receiver_adapter():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    base, geom, src, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    raw = to_raw(src[active], geom, base)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    window = cameras('tiny')
    scene = SimpleNamespace(geometry=geom, name='test', groups=[src], group_ids=[ids],
                            raw=raw, cameras=window, reference=Reference(raw), degree=3, white_background=False)
    models = [adapted_model(base, flag, 42) for flag in (False, True)]
    grad = []
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        for model in models:
            opt = torch.optim.Adam(model.decoders[2].correction.parameters(), lr=1e-4)
            before = frozen_digest(model)
            for path in ('finite_noiseless', 'awgn'):
                opt.zero_grad(set_to_none=True)
                torch.manual_seed(1042)
                with model.decoders[2].link(path, 10.):
                    loss, _ = update(model, scene, 3, 1, window, SimpleNamespace(seed=42, snr=10.),
                        path=path, frozen_inputs=[(latent,None)], render_weights={'ssim_weight':1/3,'latent_weight':1.})
                assert 0 < loss < 100
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                if path == 'finite_noiseless':
                    grad.append(model.decoders[2].correction[-1].weight.grad.clone())
                opt.step()
            assert frozen_digest(model) == before
    assert all(g.norm() > 0 for g in grad)
    assert not torch.equal(*grad)
