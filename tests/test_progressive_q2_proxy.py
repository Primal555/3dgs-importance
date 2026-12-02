from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import torch

from gaussian_jscc.codec import channel
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import Q2_PROXY_SEED, THREE_RATES, configure_stage, frozen_digest
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.progressive_q2_proxy import cache_proxies
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from gaussian_jscc.transport import decode_metadata
from test_progressive_attribute_channel import fixture


def test_q2_mean_matches_independent_channel_draws_and_preserves_lower_and_higher_prefixes():
    torch.manual_seed(138)
    torch.set_num_threads(1)
    base, _, f, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model = deepcopy(base)
    samples, first = 10, 7
    model.layer_config = replace(model.layer_config, q2_proxy_samples=samples)
    assert model.identity() != base.identity()
    adam = configure_stage(model, 2, 1e-5)
    frozen = frozen_digest(model)
    q = active.long()
    z1, gains1 = base.encode(y, q, 10)
    global_rng = torch.get_rng_state()
    z3, gains3 = model.encode(y, 3*q, 10, first_block=first)
    mean = model.mean_q1_recovery(z1, gains1, active, 10, first)
    assert torch.equal(torch.get_rng_state(), global_rng)
    manual = []
    for i in range(len(y)):
        g = torch.Generator().manual_seed(Q2_PROXY_SEED + first + i)
        noise = channel(torch.zeros(samples, *z1[i].shape), 10, generator=g)
        values = [base.advance(1, z1[i:i+1]+n, gains1[i:i+1], torch.zeros_like(y[i:i+1]),
                               active[i:i+1], 10) for n in noise]
        manual.append(torch.stack(values).mean(0))
    torch.testing.assert_close(mean, torch.cat(manual))
    z2, gains2 = model.encode(y, 2*q, 10, first_block=first, q2_proxy=mean)
    assert torch.equal(z3[..., :16], z1) and torch.equal(gains3[:, :1], gains1)
    assert torch.equal(z3[..., :48], z2) and torch.equal(gains3[:, :2], gains2)
    assert not torch.equal(z2, base.encode(y, 2*q, 10)[0])
    # q3 still uses the clean decode of the actual q2 codeword.
    clean1 = model.advance(1, z2, gains2, torch.zeros_like(y), active, 10)
    clean2 = model.advance(2, z2, gains2, clean1, active, 10)
    from gaussian_jscc.successive_channel import normalize_segment
    expected, _ = normalize_segment(model.encoders[2](torch.cat((y, y-clean2), -1), 10),
                                    active, model.layer_config.power_floor)
    torch.testing.assert_close(z3[..., 48:], expected, rtol=0, atol=0)
    rx = torch.Generator().manual_seed(1042)
    _, recovered, wire = model.forward_cached(f, y, 2*q, 10, generator=rx, first_block=first, q2_proxy=mean)
    same = torch.Generator().manual_seed(1042)
    torch.testing.assert_close(wire['received'], base.transmit(z2, 10, generator=same), atol=0, rtol=0)
    assert torch.equal(rx.get_state(), same.get_state())
    recovered[active].square().mean().backward()
    adam.step()
    assert frozen_digest(model) == frozen


def test_frozen_sender_cache_packet_and_framed_cost(tmp_path):
    torch.set_num_threads(1)
    base, geom, f, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model = deepcopy(base)
    model.layer_config = replace(model.layer_config, q2_proxy_samples=10)
    configure_stage(model, 2, 1e-5)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geom, name='small', groups=list(f.split(1)), group_ids=list(ids.split(1)),
                            raw=to_raw(f[active], geom, base))
    frozen = [(v, None) for v in y.split(1)]
    proxies, _ = cache_proxies(model, scene, frozen, 10)
    qs = list((2*active.long()).split(1))
    cache = list(torch.cat((f, y), -1).split(1))
    for clean in (False, True):
        memory, _ = decode_cached(model, scene, cache, qs, 10, 1042, noiseless=clean, q2_proxies=proxies)
        dest = tmp_path/f'new-{clean}'
        packet, cost = export_packet(model, scene, cache, qs, 10, 1042, dest, noiseless=clean)
        measured, old = export_packet(base, scene, cache, qs, 10, 1042, tmp_path/f'old-{clean}', noiseless=clean)
        torch.testing.assert_close(receive_packet(model, dest), memory, atol=0, rtol=0)
        assert packet['payload_complex_symbols'] == measured['payload_complex_symbols'] == int(active.sum())*24
        assert packet['scale_stream_bytes'] == measured['scale_stream_bytes']
        assert 'q2_proxy_samples' not in decode_metadata((dest/'metadata.bin').read_bytes())[0]['channel_config']
        assert cost['total_channel_uses'] == old['total_channel_uses']
