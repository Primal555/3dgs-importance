from types import SimpleNamespace

import torch

from gaussian_jscc import priority_second_pass as second
from gaussian_jscc.context_keep import Inputs
from gaussian_jscc.priority_reallocation import AllocationDelta, allocate, sender_inputs
from test_priority_reallocation import cost, fixture


def test_second_pass_uses_hard_first_and_immutable_anchor(monkeypatch):
    v = torch.ones(2, 256, dtype=torch.bool)
    base = torch.ones_like(v).long()
    base[0, 0] = 0
    bids = torch.rand(2, 256, 3)
    first = base.clone()
    first[0, :2] = torch.tensor([1, 0])
    final = first.clone()
    final[1, -1] = 2
    seen = []
    def inputs(data, context, device):
        seen.append(context)
        return context.float()
    def solve(net, features, scores, valid, context, cap, gaps, *, joint_only):
        assert joint_only
        assert scores is bids and valid is v and cap == 50000 and torch.equal(context.float(), features)
        return {'joint': (first if len(seen) == 1 else final, cap)}
    monkeypatch.setattr(second, 'sender_inputs', inputs)
    monkeypatch.setattr(second, 'allocate', solve)
    z = second.two_passes(None, SimpleNamespace(valid=v), base, bids, 50000, (.8, .7), 'cpu')
    assert len(seen) == 2 and seen[0] is base and seen[1] is first
    assert z['first'][0] is first and z['second'][0] is final


def test_zero_correction_keeps_second_equal_and_rechecks_charges():
    scene, valid, base, bids = fixture()
    data = Inputs(torch.randn(*base.shape, 187), valid, valid.sum(1),
                  torch.randint(256, (*base.shape, 3)), torch.rand(*base.shape, 3))
    cap = cost(scene, base)
    net = AllocationDelta(199, .18)
    gap = (.6, .8)
    out = second.two_passes(net, data, base, bids, cap, gap, 'cpu')
    q, uses = allocate(net, sender_inputs(data, base, 'cpu'), bids, valid, base, cap, gap)['joint']
    for stage in ('first', 'second'):
        after, spent, seconds = out[stage]
        assert torch.equal(after, q) and spent == uses == cost(scene, after) <= cap and seconds >= 0
