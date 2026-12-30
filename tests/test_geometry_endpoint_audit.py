from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.geometry_endpoint_audit import HEAD, attribution, decode_grid, decoder_grid
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from test_conditional_delivery import delivery
from test_spatial_content import content
from test_wire_prefix_repair import pair


def test_attribution_splits_interactions_and_sums_to_net_delta():
    values = {}
    for i in range(8):
        key = f'{i:03b}'
        channel, head, rest = map(int, key)
        values[key] = 30 + channel - 2*head + 6*head*rest + 3*channel*head*rest
    assert attribution(values) == pytest.approx(dict(channel=2, geometry_head=2, decoder_rest=4))


@pytest.mark.parametrize('tier, finite', [(2, False), (2, True), (3, False), (3, True)])
@torch.no_grad()
def test_grouped_replay_matches_independent_decodes(delivery, tier, finite):
    _, a, geom, f, q = delivery
    scene = SimpleNamespace(geometry=geom)
    b = deepcopy(a)
    for p in b.decoders.parameters():
        p.add_(torch.randn_like(p)*.01)
    for p in b.delivery_decoder.parameters():
        p.add_(torch.randn_like(p)*.01)
    models = (a, b)
    grid = decoder_grid(models)
    q = torch.full_like(q, tier)
    data = masked_batch(a, f, q)
    inputs, layouts = [data, data, data[:1]], [q, q, q[:1]]
    decoded = decode_grid(models, grid, scene, inputs, layouts, 10., 1042, finite, 2)
    assert len(decoded) == 8
    for key, actual in decoded.items():
        channel, head, rest = map(int, key)
        control = deepcopy(models[channel])
        states = [model.delivery_decoder.state_dict() for model in models]
        control.delivery_decoder.load_state_dict({
            k: states[head if k in HEAD else rest][k] for k in states[0]})
        ref = decode_cached(control, scene, inputs, layouts, 10., 1042, noiseless=finite)[0]
        assert torch.equal(actual, ref), key
