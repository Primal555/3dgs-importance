import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.data import Geometry, to_raw
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, THREE_RATES, configure_stage, frozen_digest
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.progressive_pair_channel import PairMatcher, make_pair_codec, nearest_pairs
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_progressive_attribute_channel import fixture


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(34)
    torch.set_num_threads(1)


def test_nearest_pairs_match_greedy_and_respect_received_world_metric():
    coords = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [2, 2, 0], [8, 8, 8], [0, 0, 0]])
    span = np.array([4., 1., 1.])
    for subset in (coords, coords[1:]):
        expected = np.arange(len(subset))
        pairs = [(np.sum(((a-b)*span)**2), i, j) for i, a in enumerate(subset) for j, b in enumerate(subset) if i<j]
        for _, i, j in sorted(pairs):
            if expected[i] == i and expected[j] == j:
                expected[i], expected[j] = j, i
        np.testing.assert_array_equal(nearest_pairs(subset, span), expected)


@pytest.mark.parametrize('mode', ['nearest', 'random'])
def test_transform_uses_only_active_q3_donors_in_each_block(mode):
    matcher = PairMatcher(mode)
    matcher.set_geometry(Geometry([0,0,0], [1,2,3], 16))
    xyz = torch.rand(3, 10, 3)
    q = torch.tensor([[3,2,3,3,1,1,0,2,3,3], [0,0,0,0,0,0,1,0,0,0], [3]*10])
    pair = matcher.layout(xyz, q)
    x = torch.randn(3, 10, 12, requires_grad=True)
    y = pair.transform(x)
    assert torch.equal(y[q != 3], x[q != 3])
    assert pair.high.sum().item() == 7
    for i in range(len(x)):
        alone = matcher.layout(xyz[i:i+1], q[i:i+1])
        assert torch.equal(pair.partner[i], alone.partner[0])
    torch.testing.assert_close(y.square().sum(), x.square().sum())
    torch.testing.assert_close(pair.transform(y), x)
    pair.transform(y).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert len(matcher.cache) == 2


@pytest.mark.parametrize('mode', ['random', 'nearest'])
def test_q3_model_preserves_every_prefix_and_decodes_real_packet(tmp_path, mode):
    base, geom, features, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model = make_pair_codec(base, mode, 32)
    pointwise = make_pair_codec(base, 'pointwise', 32)
    assert model.identity() != pointwise.identity()
    model.set_scene_geometry(geom)
    for key, tensor in pointwise.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], tensor, rtol=0, atol=0)
    q = torch.tensor([[3,1,2,3,3,2,3,0], [0,2,1,3,3,3,0,0]])
    xyz = delivered_positions(features[..., :3], q, model.cfg)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geom, name='fixture', groups=[features], group_ids=[ids],
                            raw=to_raw(features[active], geom, model))
    cached = [torch.cat((features,y), dim=-1)]
    optimizer = configure_stage(model, 3, 1e-4)
    frozen = frozen_digest(model)
    _, recovered, _ = model.forward_cached(features, y, q, 10.)
    (recovered[q==3]-y[q==3]).square().mean().backward()
    for parameter in (model.encoders[2].detail_offset, model.decoders[2].detail_offset):
        assert parameter.grad.abs().sum() > 0
    optimizer.step()
    assert frozen_digest(model) == frozen
    sent, scales = model.encode(y, q, 10., xyz=xyz)
    original, oldscales = base.encode(y, q, 10.)
    torch.testing.assert_close(sent[..., :48], original[..., :48], rtol=0, atol=0)
    torch.testing.assert_close(scales[:, :2], oldscales[:, :2], rtol=0, atol=0)
    capped = q.clamp_max(2)
    capped_sent, capped_scales = model.encode(y, capped, 10.)
    a, _ = model.receive(capped_sent, capped_scales, capped, xyz, 10.)
    b, _ = base.receive(original[..., :48], oldscales[:, :2], capped, xyz, 10.)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    receivers = LayeredAttributeCodec(copy.deepcopy(model.semantic), LayerConfig(**model.layer_config.to_dict()))
    receivers.load_state_dict(model.state_dict())
    for noiseless in (True, False):
        folder = tmp_path/str(noiseless)
        measured, _ = export_packet(model, scene, cached, [q], 10., 83, folder, noiseless=noiseless)
        assert measured['payload_complex_symbols'] == sum(int((q==i).sum())*k for i,k in enumerate(THREE_RATES))
        expected,_ = decode_cached(model, scene, cached, [q],10.,83,noiseless=noiseless)
        torch.testing.assert_close(receive_packet(receivers, folder), expected, atol=0, rtol=0)
