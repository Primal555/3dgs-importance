import copy

import pytest
import torch

from gaussian_jscc import pair_analog, pair_frame
from gaussian_jscc.center_jscc import CenterJSCC
from gaussian_jscc.center_link import Section, pack, pilot, receive, send, transmit, unpack
from gaussian_jscc.center_reliability import Evidence, Reliability, evidence, third_round
from gaussian_jscc.center_reliability_evaluation import agreement, ledger
from gaussian_jscc.center_reliability_experiment import loss_for
from gaussian_jscc.range_curve import CurveRangeJSCC


@pytest.fixture
def setup():
    torch.manual_seed(18)
    net, ranges = CenterJSCC(), CurveRangeJSCC()
    page = Section(torch.tensor([128, 32, 50, 96, 117]))
    x = torch.rand(len(page.mass), 4, 3)
    return net, ranges, page, x


@pytest.mark.parametrize('length', [6, 9])
def test_waveform_cost_noise_and_frozen_reproduction(setup, length, monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError('unexpected legacy transmission')

    for module, names in ((pair_frame, ('arrange', 'framing', 'signal', 'parse_frame')),
                          (pair_analog, ('_encode', '_fit_phase', 'send_world'))):
        for name in names:
            monkeypatch.setattr(module, name, reject)
    net, ranges, page, x = setup
    rx, rr, remote = copy.deepcopy((net, ranges, page))
    tx_tables, tables = net.tables(), rx.tables()
    streams = transmit(net, ranges, page, x, tx_tables, 8.37)
    fields = pack(page, streams, 'joint', length, True)
    cost = ledger(page, streams, length)
    first = torch.cat(fields[:3])
    supplement = torch.cat(fields[3:])
    extra = third_round(page, streams, length, 35, None)
    assert torch.equal(extra, supplement)
    assert sum(cost.values()) == 32+len(first)+2*len(extra)
    assert extra.square().sum().item() == pytest.approx(len(extra), rel=2e-6)
    for snr in (None, 5., 8.37, 15.):
        signal = send(page, streams, 'joint', length, True, 35, snr)
        three = third_round(page, streams, length, 35, snr)
        power = pilot(x, 35, snr)
        expected = receive(rx, rr, remote, tables, signal, power, 'joint', length, True)
        twice = evidence(rx, rr, remote, tables, signal, power, length)
        more = evidence(rx, rr, remote, tables, signal, power, length, three)
        torch.testing.assert_close(twice.fuse()[0], expected, rtol=0, atol=0)
        for item in (twice, more):
            torch.testing.assert_close(item.fuse(Reliability())[0], item.fuse()[0], rtol=0, atol=0)
            if snr is None:
                torch.testing.assert_close(item.fuse()[0], x[page.valid], atol=2e-5, rtol=0.)
            else:
                assert torch.isfinite(item.features).all()
        if snr is not None:
            assert not torch.equal(three-extra, signal[len(first):]-supplement)
    with pytest.raises(ValueError, match='truncated'):
        evidence(rx, rr, remote, tables, signal, power, length, three[:-1])
    with pytest.raises(ValueError, match='unconsumed'):
        evidence(rx, rr, remote, tables, signal, power, length, torch.cat((three, three[:1])))


def test_repeated_evidence_uses_physical_power_and_only_present_copies(setup, monkeypatch):
    net, ranges, page, x = setup
    tables = net.tables()
    streams = transmit(net, ranges, page, x, tables, 10.)
    wave = send(page, streams, 'joint', 9, True, 33, 10.)
    third = third_round(page, streams, 9, 33, 10.)
    root, _, r, r2, copies, d = unpack(page, wave, 'joint', 9, True)
    _, _, _, r3, more, d2 = unpack(page, third, 'joint', 9, True, supplement=True)
    seen = {}
    forward, decode = ranges.receiver.forward, net.root.decode

    def receiver(y, levels, lengths, pilot, *, channel_power):
        seen['rx'] = (y, pilot, channel_power)
        return forward(y, levels, lengths, pilot, channel_power=channel_power)

    def observer(y, table, power, repeats):
        seen['root'] = (y, power, repeats)
        return decode(y, table, power, repeats)

    monkeypatch.setattr(ranges.receiver, 'forward', receiver)
    monkeypatch.setattr(net.root, 'decode', observer)
    item = evidence(net, ranges, page, tables, wave, .1, 9, third)
    torch.testing.assert_close(seen['rx'][0], (r+r2+r3)/3)
    assert seen['rx'][1:] == (.1/3, .1)
    torch.testing.assert_close(seen['root'][0], root)
    assert seen['root'][1] == .1
    torch.testing.assert_close(seen['root'][2], copies[0]+more[0])
    assert not seen['root'][2][1,:,6:].any()
    direct = net.absolute.decode((d+d2)*.5, tables[2], .05)[..., 0]
    torch.testing.assert_close(item.direct, direct)


def test_reencode_checks_and_training_ownership(setup, monkeypatch):
    net, ranges, page, x = setup
    tables = net.tables()
    streams = transmit(net, ranges, page, x, tables, 5.)
    wave = send(page, streams, 'joint', 6, True, 15, 5.)
    head = Reliability()
    calls = []
    for module in (net.root, net.delta, net.absolute):
        def capture(*args, original=module.encode):
            calls.append(original)
            return original(*args)
        monkeypatch.setattr(module, 'encode', capture)
    obs = evidence(net, ranges, page, tables, wave, .3, 6)
    assert len(calls) == 4
    assert obs.features.shape == (*obs.direct.shape, 28)
    truth = x[page.valid]
    loss = loss_for(head, obs, truth, torch.ones(3), torch.ones(len(truth)))
    loss.backward()
    assert head.layers[-1].weight.grad.norm() > 0
    assert all(p.grad is None for p in (*net.parameters(), *ranges.parameters()))


def test_worst_disagreement_respects_point_counts():
    a = torch.zeros(2, 3)
    b = torch.tensor([[.1, .2, .3], [.1, -2., .3]])
    obs = Evidence(a, b, a, None)
    weight = torch.tensor([199, 1])
    assert agreement(obs, torch.ones_like(a), torch.stack((a[0], b[1])), torch.ones(3), weight) == .5
