from dataclasses import make_dataclass
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import spatial_cross_check as check
from test_spatial_content import activate, content
from test_wire_prefix_repair import pair, forward


@torch.no_grad()
def test_cross_ablation_scopes(content):
    model, _, f, q = content
    activate(model)
    original = forward(model, f, q)
    with check.exchange(model.encoders, False):
        assert not torch.equal(original[2]['transmitted'], forward(model, f, q)[2]['transmitted'])
    with pytest.raises(RuntimeError), check.exchange(model.decoders, False):
        assert not torch.equal(original[1], forward(model, f, q)[1])
        raise RuntimeError
    assert torch.equal(original[1], forward(model, f, q)[1])


def test_four_observations_same_packet_and_contrasts(content, monkeypatch):
    model, _, _, _ = content
    rx = make_dataclass('Rx', ['power', 'unit', 'gains'])(.097, object(), object())
    tx = SimpleNamespace(clean=object())
    packet = object()

    def decode(attr, observed, state, batch):
        assert state.unit is rx.unit and state.gains is rx.gains
        return int(observed is packet)*2 + int(state.power > 0)
    monkeypatch.setattr(check, 'decoded_scene', decode)
    row = {}
    for sender in (True, False):
        row.update(check.evaluate_packet(model, tx, packet, rx, 2, lambda x: dict.fromkeys(check.METRICS, x),
                                         sender=sender))
    assert len(row) == 10
    assert [row[key]['source_mse'] for key in 'ABCD'] == [0, 1, 2, 3]
    row['D_tx']['photo_psnr'] += 2.
    result = check.paired_effects([dict(scores=row)])
    assert result['receiver_changes']['DB']['source_mse'] == 2
    s = result['spatial_changes']['D']
    assert s['interaction']['photo_psnr'] == s['rx_given_tx']['photo_psnr'] == -2
    assert s['tx_alone']['photo_psnr'] == 2
