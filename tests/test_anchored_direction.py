from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.progressive_power_cache import replay_fields


def test_packet_replay_keeps_actual_receiver_and_transmitted_prefix(tmp_path):
    raw = SimpleNamespace(counts=[2, 1], tiers=torch.tensor([1, 2, 2]), received=torch.randn(3, 48))
    tx = SimpleNamespace(clean=raw)
    rx = SimpleNamespace(unit=torch.randn(3, 3), gains=torch.randn(2, 2),
                         frame=torch.randn(6), power=.1)
    sent = raw.received.clone()
    sent[:, :16] *= 2
    fields = replay_fields(tx, rx, sent)
    torch.save(fields, tmp_path/'packet.pt')
    saved = torch.load(tmp_path/'packet.pt', weights_only=True)
    assert torch.equal(saved['sent'], sent)
    assert torch.equal(saved['unit'], rx.unit)
    assert torch.equal(saved['gains'], rx.gains)
    assert saved['counts'].tolist() == [2, 1]
    with pytest.raises(ValueError):
        replay_fields(tx, rx, sent[:2])
