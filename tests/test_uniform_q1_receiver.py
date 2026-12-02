from dataclasses import replace
from types import SimpleNamespace

import torch

from gaussian_jscc.data import to_raw
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, THREE_RATES, state_digest
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_progressive_attribute_channel import fixture


def test_uniform_q1_uses_only_delivered_context_and_keeps_mixed_and_higher_paths(tmp_path):
    torch.manual_seed(123)
    torch.set_num_threads(1)
    base, geom, f, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    base.layer_config = replace(base.layer_config, neighbor_mixed_only=True)
    base.neighbor_enabled.fill_(True)
    base.eval()
    initial = []
    for mode in ('pointwise', 'spatial'):
        torch.manual_seed(42)
        config = replace(base.layer_config, uniform_q1_receiver=mode)
        model = LayeredAttributeCodec(base.semantic, config).eval()
        missing, extra = model.load_state_dict(base.state_dict(), strict=False)
        assert missing and all(k.startswith('q1_receiver.') for k in missing) and not extra
        initial.append(state_digest(model.q1_receiver.state_dict()))
        model.set_scene_geometry(geom)
        q = active.long()
        q[1, 0] = 3
        xyz = delivered_positions(f[..., :3], q, model.cfg)
        z, g = model.encode(y, q, 10)
        bz, bg = base.encode(y, q, 10)
        assert torch.equal(z, bz) and torch.equal(g, bg)
        rx = model.transmit(z, 10, generator=torch.Generator().manual_seed(7))
        clean, core = base.receive(rx, g, q, xyz, 10)
        output, _ = model.receive(rx, g, q, xyz, 10)
        assert torch.equal(clean, output)
        with torch.no_grad():
            model.q1_receiver.readout.bias.fill_(0.1)
        output, new_core = model.receive(rx, g, q, xyz, 10)
        assert torch.equal(core, new_core) and torch.equal(output[1], clean[1])
        torch.testing.assert_close(output[0], clean[0]+0.1)
        for tier in (2, 3):
            high = tier*active.long()
            symbols, scales = model.encode(y, high, 10)
            a, _ = base.receive(symbols, scales, high, xyz, 10)
            b, _ = model.receive(symbols, scales, high, xyz, 10)
            assert torch.equal(a, b)

        ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
        scene = SimpleNamespace(geometry=geom, name='small', groups=[f], group_ids=[ids],
                                raw=to_raw(f[active], geom, base))
        cached, qs = [torch.cat((f, y), -1)], [q]
        packet = tmp_path/mode
        export_packet(model, scene, cached, qs, 10., 1042, packet)
        rendered, _ = decode_cached(model, scene, cached, qs, 10., 1042)
        torch.testing.assert_close(receive_packet(model, packet), rendered, atol=2e-5, rtol=1e-5)
    assert initial[0] == initial[1]
