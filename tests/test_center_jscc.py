import copy

import numpy as np
import pytest
import torch

from gaussian_jscc import pair_analog, pair_frame, sibling_center_positions, sibling_position_channel
from gaussian_jscc.center_evaluation import metrics, validate_budget
from gaussian_jscc.center_experiment import make_schedule, visit
from gaussian_jscc.center_jscc import CenterJSCC
from gaussian_jscc.center_link import (Section, pack, pilot, receive, received_scales, send,
                                       subcenters, transmit)
from gaussian_jscc.range_curve import CurveRangeJSCC


@pytest.fixture()
def sample():
    torch.manual_seed(13)
    sizes = torch.tensor([128, 1, 32, 33, 53, 64, 70, 96, 97, 125])
    x = torch.rand(len(sizes), 4, 3)*.6+.2
    return CenterJSCC(), CurveRangeJSCC().requires_grad_(False), sizes, x


def test_matches_page_means_and_source_order():
    rng = np.random.default_rng(13)
    grid = rng.integers(0, 65536, (4937, 3))
    q = rng.integers(0, 4, len(grid), dtype=np.uint8)
    ids, _, counts = pair_frame.source_order(q)
    centers, sizes, points = subcenters(grid, q)
    active = Section(sizes)
    assert points.sum() == len(ids)
    bands = sibling_position_channel.analyze(grid[ids]/65535., counts)
    fields = active.split(centers)
    torch.testing.assert_close((active.mix@fields)[active.valid], centers[active.valid])
    np.testing.assert_allclose(fields[:, 0].numpy(), .5*(bands[10]+1), atol=1.e-6)
    for layer, coords in zip((9, 8), active.rows):
        np.testing.assert_allclose(fields[coords].numpy(), bands[layer], atol=1.e-6)


@pytest.mark.parametrize('k', [3, 6, 9])
def test_neural_only_equal_energy_and_matched_channel(sample, monkeypatch, k):
    def reject(*args, **kwargs):
        raise AssertionError('unexpected legacy symbol mapping or side payload')
    for module, names in ((pair_frame, ('arrange', 'framing', 'signal', 'parse_frame')),
                          (pair_analog, ('phase', '_encode', '_fit_phase', 'send_world')),
                          (sibling_center_positions, ('_fit_phase', 'decode_center_phases')),
                          (sibling_position_channel, ('_encode', '_decode'))):
        for name in names:
            monkeypatch.setattr(module, name, reject)
    net, ranges, sizes, x = sample
    page = Section(sizes)
    symbols = transmit(net, ranges, page, x, net.tables(), 5.)
    rx, rx_range = copy.deepcopy(net), copy.deepcopy(ranges)
    shape = Section(sizes.clone())
    ref = rx.tables()
    seen = []
    for mode in ('repeat', 'absolute'):
        cost = validate_budget(page, symbols, mode, k, True)
        wire = send(page, symbols, mode, k, True, 19, None)
        assert cost['extra'] == int(page.valid.sum())*k*3
        assert sum(cost.values()) == len(wire)+32
        assert wire.detach().square().sum().item() == pytest.approx(len(wire), rel=1.e-6)
        decoded = receive(rx, rx_range, shape, ref, wire, 0., mode, k, True)
        torch.testing.assert_close(decoded, x[page.valid], atol=2.e-5, rtol=0.)
        with pytest.raises(ValueError, match='truncated'):
            receive(rx, rx_range, shape, ref, wire[:-1], 0., mode, k, True)
        with pytest.raises(ValueError, match='unconsumed'):
            receive(rx, rx_range, shape, ref, torch.cat((wire,wire[:1])), 0., mode, k, True)
        noisy = send(page, symbols, mode, k, True, 19, 5.)
        seen.append(noisy-wire)
        assert torch.isfinite(receive(rx,rx_range,shape,ref,noisy,pilot(x,19,5.),mode,k,True)).all()
    torch.testing.assert_close(*seen, atol=3.e-7, rtol=0.)
    assert not torch.equal(seen[0][:12], seen[0][-12:])


@pytest.mark.parametrize('joint', [False, True])
def test_joint_training_gradients_and_separate_source(sample, joint):
    net, ranges, sizes, x = sample
    page = Section(sizes)
    n = int(page.valid.sum())
    pack = x, page, torch.ones(n), torch.ones(3)
    loss, _ = visit(net,ranges,pack,5.,31,9,True,joint=joint)
    loss.backward()
    for module in (net.root, net.delta, net.absolute, net.fuse):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
                   for p in module.parameters())
    assert all(p.grad is None for p in ranges.parameters())
    tables = net.tables()
    a = transmit(net,ranges,page,x,tables,5.)
    with torch.no_grad():
        net.root.map[-1].bias.add_(1.)
    b = transmit(net,ranges,page,x,net.tables(),5.)
    assert not torch.equal(a[0],b[0]) and torch.equal(a[-1],b[-1])


def test_no_phantom_details_and_weighted_tail(sample):
    net, ranges, _, x = sample
    page = Section(torch.tensor([7]))
    s = transmit(net, ranges, page, x[:1], net.tables(), 10.)
    assert not s[1].numel() and not s[2].numel()
    wire = send(page,s,'repeat',9,True,14,None)
    assert len(wire) == 36+27
    z = receive(net, ranges,page,net.tables(),wire,0.,'repeat',9,True)
    torch.testing.assert_close(z,x[:1,0])
    a = metrics(torch.tensor([[0.,0.,0.],[2.,0.,0.]]),torch.zeros(2,3),torch.ones(3),torch.tensor([199,1]))
    assert a['rmse'] == pytest.approx((4/200)**.5)
    assert a['tail_rms'] == pytest.approx(2**.5)


def test_joint_nested_observations_and_partial_pages(sample):
    net, ranges, sizes, x = sample
    rx, rr = copy.deepcopy(net), copy.deepcopy(ranges)
    page, receiver = Section(sizes), Section(sizes.clone())
    n = int(page.valid.sum())
    streams = transmit(net, ranges, page, x, net.tables(), 8.37)
    root, _, _, child = streams
    control = validate_budget(page, streams, 'absolute', 9, True)
    short = validate_budget(page, streams, 'joint', 6, True)
    long = validate_budget(page, streams, 'joint', 9, True)
    assert short == control and long['extra'] == short['extra']+9*n
    fields = pack(page, streams, 'joint', 9, True)
    chunks = fields[4].view(-1, 3, 2).split((3*page.valid.sum(1)).tolist())
    for j, chunk in enumerate(chunks):
        assert torch.equal(chunk.transpose(0, 1), root[j, :, :2*len(chunk)].reshape(3, -1, 2))
    start = sum(len(z) for z in fields[:4])
    for snr in (None, 8.37):
        small = send(page, streams, 'joint', 6, True, 37, snr)
        large = send(page, streams, 'joint', 9, True, 37, snr)
        single = send(page, streams, 'absolute', 9, True, 37, snr)
        assert torch.equal(small, large[:len(small)])
        assert torch.equal(large[:start], single[:start])
        direct = torch.cat((small[start+9*n:].reshape(n, 3, 12),
                            large[len(small):].reshape(n, 3, 6)), -1)
        assert torch.equal(direct, single[start:].reshape_as(child))
        if snr is not None:
            assert not torch.equal(large[:36]-fields[0][:36], large[start:start+36]-fields[4][:36])
        power = pilot(x, 37, snr)
        for k, wave in ((6, small), (9, large)):
            y = receive(rx, rr, receiver, rx.tables(), wave, power, 'joint', k, True)
            assert torch.isfinite(y).all()
            if snr is None:
                torch.testing.assert_close(y, x[page.valid], atol=2e-5, rtol=0.)
        with pytest.raises(ValueError, match='truncated'):
            receive(rx, rr, receiver, rx.tables(), small, power, 'joint', 9, True)
        with pytest.raises(ValueError, match='unconsumed'):
            receive(rx, rr, receiver, rx.tables(), large, power, 'joint', 6, True)
    for k, twice in ((3, True), (6, False)):
        with pytest.raises(ValueError):
            pack(page, streams, 'joint', k, twice)


def test_physical_snr_and_combined_noise_are_distinct(sample, monkeypatch):
    _, ranges, sizes, _ = sample
    page = Section(sizes)
    curve, decoder = ranges.sender, ranges.receiver
    seen = {}
    amplitude, restore = curve.amplitude, decoder.restore

    def spy_amplitude(snr):
        seen['tx'] = snr
        return amplitude(snr)

    def spy_restore(y, levels, lengths, power, repair):
        seen['effective'] = power
        seen['y'] = y
        return restore(y, levels, lengths, power, repair)

    monkeypatch.setattr(curve, 'amplitude', spy_amplitude)
    monkeypatch.setattr(decoder, 'restore', spy_restore)
    a, b = torch.randn(2, len(page.lengths), 30)
    power = 10**(-8.37/10)
    received_scales(ranges, page, a, power, b)
    assert seen['tx'] == pytest.approx(8.37) and seen['effective'] == power/2
    assert torch.equal(seen['y'], (a+b)*.5)
    received_scales(ranges, page, a, power)
    assert seen['tx'] == pytest.approx(8.37) and seen['effective'] == power


def test_continuous_training_balances_budget_scene_and_noise():
    layouts = {(scene, t): [1, 2, 3] for t in range(4) for scene in ('truck', 'playroom')}
    schedule = make_schedule(layouts, 42, True)
    assert len(schedule) == 2000
    assert len({v[2] for v in schedule if v[2] is not None}) == 1600
    assert len({v[-1] for v in schedule}) == 2000
    for key in layouts:
        for k in (6, 9):
            xs = [v[2] for v in schedule if v[:2] == key and v[4] == k]
            assert xs.count(None) == 25
            for db in (5., 7.5, 10., 12.5):
                assert sum(db <= x < db+2.5 for x in xs if x is not None) == 25
