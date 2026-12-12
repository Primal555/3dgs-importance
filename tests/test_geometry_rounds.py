import copy

import numpy as np
import pytest
import torch

from gaussian_jscc.center_detail import transmit_details, unpack_details
from gaussian_jscc.center_full_link import gain_signal
from gaussian_jscc.gain_rounds import GainCode, GainPrior, calibrated
from gaussian_jscc.geometry_rounds import (RangeEvidence, detail_heads, detail_rounds, joint_mean,
                                           modes, range_refs, range_round, receive_scales, recover,
                                           repeated_ranges, unpack_rounds)
from gaussian_jscc.geometry_rounds_train import detail_batch, detail_loss, scale_batch, scale_loss
from gaussian_jscc.geometry_rounds_render import enhanced
from gaussian_jscc.lower_jscc import network, supplement
from gaussian_jscc.lower_precision import ScalePrecision
from gaussian_jscc.range_curve import CurveRangeJSCC
from gaussian_jscc.sibling_position_channel import analyze, band_rows


@pytest.fixture
def example():
    torch.manual_seed(72)
    counts = np.array([256, 213, 91, 1])
    source = np.random.default_rng(72).integers(65536, size=(counts.sum(), 3))/65535.
    values = analyze(source, counts)[:8]
    net = network()
    return counts, values, net, detail_heads(net), CurveRangeJSCC(), ScalePrecision(), RangeEvidence()


def test_three_observations_keep_distinct_hypotheses():
    # The first two ambiguous messages disagree. The third supports the second one.
    grid = torch.tensor([.1, .9])
    iq = torch.tensor([[1.,0.],[-1.,0.]])
    y = torch.tensor([[1.,0.,-1.,0.,-1.,0.]])
    torch.testing.assert_close(joint_mean(y[:,:4], iq.repeat(1,2), grid, .1), torch.tensor([.5]))
    torch.testing.assert_close(joint_mean(y, iq.repeat(1,3), grid, .1), torch.tensor([.9]))
    with pytest.raises(ValueError):
        joint_mean(y, iq, grid, 0.)


def test_global_reference_matches_first_two_transmitters(example):
    _, _, _, _, ranges, scale, _ = example
    grid, refs = range_refs(ranges, scale, .1)
    logs = grid[:90].view(-1, 3)
    levels = torch.zeros(len(logs), dtype=torch.long)
    expected = ranges.sender(logs, levels, levels.float()+1, 10.)
    torch.testing.assert_close(refs[:90,:10], expected.view(-1,10))
    torch.testing.assert_close(refs.square().sum(1), torch.full_like(grid, 8.))


def test_range_budget_independent_rx_and_continuous_inverse(example):
    counts, src, net, heads, ranges, scale, third = example
    rxnet, rxheads, rxranges, rxscale, rxthird = copy.deepcopy((net,heads,ranges,scale,third))
    wire = transmit_details(net, ranges, src, counts, None, 31)
    fine = supplement(scale, src, counts, 3, None, 61)
    other = range_round(third, src, counts, None, 71)
    again = repeated_ranges(ranges, src, counts, None, 71)
    true_base = torch.cat([r.view(-1,2) for _,_,r,_ in unpack_details(wire,counts)])
    assert torch.equal(again, true_base)
    assert other.shape == again.shape and len(other)*3 == len(fine)*5
    assert other.square().sum().item() == pytest.approx(len(other), rel=1.e-6)
    logs = receive_scales(rxranges, rxscale, wire, counts, 0., fine, other, rxthird)
    for k in ('triple','repeat','complementary_all'):
        profile, n, repeat = modes()[k]
        messages = detail_rounds(net, heads, src, counts, None, 101, profile, rounds=n, repeat=repeat)
        bands = recover(rxnet, wire, counts, 0., logs, heads=rxheads, messages=messages,
                        profile=profile, repeat=repeat)
        for a,b in zip(bands,src):
            np.testing.assert_allclose(a, b, atol=2.e-5, rtol=0.)
    for bad in (other[:-1], torch.cat([other,other[:1]]), other*torch.nan):
        with pytest.raises(ValueError):
            receive_scales(rxranges, rxscale, wire, counts, .1, fine, bad, rxthird)
    moments = dict(mean=torch.ones(8,3), std=torch.ones(8,3))
    pred = receive_scales(rxranges,rxscale,wire,counts,.1,fine,other,rxthird,prior=moments)
    assert all(torch.isfinite(x).all() for x in pred)


def test_detail_prefixes_paired_noise_and_complex_cost(example):
    counts, src, net, heads, *_ = example
    actual, clean = {}, {}
    for key, (profile, rounds, repeat) in modes().items():
        expected = sum(n*k*3 for n,k in zip(band_rows(counts), profile))
        args = dict(rounds=rounds, repeat=repeat)
        actual[key] = detail_rounds(net, heads, src, counts, 5., 123, profile, **args)
        clean[key] = detail_rounds(net, heads, src, counts, None, 123, profile, **args)
        assert len(clean[key]) == rounds
        for signal in clean[key]:
            assert signal.shape == (expected,2)
            assert signal.square().sum().item() == pytest.approx(expected, rel=2.e-6)
    assert torch.equal(actual['twice'][0], actual['triple'][0])
    for a,b in [('repeat','complementary'), ('repeat_all','complementary_all')]:
        assert torch.equal(clean[a][0],clean[a][1])
        assert not torch.equal(actual[a][0],actual[a][1])
        assert not torch.equal(clean[b][0],clean[b][1])
        for k in range(2):
            torch.testing.assert_close(actual[a][k]-clean[a][k], actual[b][k]-clean[b][k])
    one = unpack_rounds(actual['triple'],counts,modes()['triple'][0])
    all_iq = unpack_rounds(actual['complementary_all'],counts,modes()['complementary_all'][0])
    for j,(x,y) in enumerate(zip(one, all_iq)):
        w = 2*heads[j].width
        torch.testing.assert_close(x,torch.cat([y[...,:2],y[...,w:w+2]],-1))
    msg = actual['triple'][0]
    for invalid in (msg[:-1],msg*torch.nan,torch.cat([msg,msg])):
        with pytest.raises(ValueError):
            unpack_rounds((invalid,),counts,modes()['triple'][0])


def test_gradients_reach_neural_supplements(example):
    _,_,net,heads,ranges,scale,third = example
    for model in (net, ranges, scale):
        model.requires_grad_(False)
    case = detail_batch(net[0], (torch.rand(128),torch.rand(128)), 64, 6.73, 609)
    detail_loss(net[0], heads[0], case, 2, 2).sum().backward()
    batch = scale_batch(torch.rand(24,3)*16, ranges, scale, 8.37, 711, 12)
    scale_loss(third,batch).sum().backward()
    for curve in (*heads[0].parts,third.curve):
        grad = curve.map[-1].weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0
    assert not any(v.grad is not None for model in (net,scale,ranges) for v in model.parameters())


@torch.no_grad()
def test_render_variants_use_actual_received_iq_counts(example):
    counts, values, net, heads, ranges, scale, third = example
    wave = transmit_details(net,ranges,values,counts,5.,16)
    fine = supplement(scale,values,counts,3,5.,40)
    costs = {}
    for name in ('global','scale','repeat_scale','small','twice','triple','repeat','complementary'):
        ledger = {}
        bands = enhanced(name,net,scale,ranges,heads,third,values,counts,wave,fine,.31,5.,0,ledger)
        assert all(x.shape == y.shape and np.isfinite(x).all() for x,y in zip(bands,values))
        costs[name] = sum(ledger.values())
    assert costs['global'] == 0
    assert costs['scale'] == costs['repeat_scale'] == len(fine)*5//3
    assert costs['repeat'] == costs['complementary']
    assert costs['triple']-costs['twice'] == costs['twice']-costs['scale'] == 3*sum(map(len,values))
    assert costs['small']-costs['scale'] == 6*sum(map(len,values[3:]))


def test_gain_code_and_prior_do_not_need_source_or_test_statistics():
    torch.manual_seed(817)
    source = .4+torch.rand(24,3)
    counts = dict(truck=.2+torch.rand(640,3), playroom=.2+torch.rand(640,3))
    prior = calibrated(counts)
    counts['truck'][512:] *= 100
    torch.testing.assert_close(calibrated(counts).mean,prior.mean)
    tx = GainCode()
    rx = copy.deepcopy(tx)
    previous = None
    for n in (1,2,3):
        clean = tx.send(source,None,732,n)
        wave = tx.send(source,5.,732,n)
        assert len(clean) == n*2*source.numel()
        assert clean.square().sum().item() == pytest.approx(len(clean),rel=1.e-6)
        torch.testing.assert_close(rx.receive(clean,source.shape,0.,n), source,atol=1.e-5,rtol=0.)
        assert torch.isfinite(rx.receive(wave,source.shape,.3,n)).all()
        if previous is not None:
            assert torch.equal(wave[:len(previous)], previous)
        previous = wave
        with pytest.raises(ValueError):
            rx.receive(wave[:-1],source.shape,.3,n)
    curve = network()[0]
    table = curve.dictionary()
    y = gain_signal(source,curve,table,732,5.)
    restored = GainPrior(**prior.state_dict()).receive(y,curve,table,.3)
    assert np.isfinite(restored).all() and (restored>0).all()
