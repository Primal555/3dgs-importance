from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import pair_analog as analog, pair_burst as burst, pair_frame as frame
from gaussian_jscc.range_curve import CurveRangeJSCC
from gaussian_jscc.range_evaluation import clean_range_errors
from gaussian_jscc.range_experiment import make_schedule, calibrate, update
from gaussian_jscc.range_geometry import Layout
from gaussian_jscc.range_jscc import RangeJSCC
from gaussian_jscc.sibling_center_positions import CenterProfile
from gaussian_jscc.sibling_control import SYNC
from gaussian_jscc.sibling_local_positions import LocalProfile
from gaussian_jscc.sibling_position_channel import RATES, PositionProfile, analyze


def profile():
    base = PositionProfile(np.full((len(RATES), 3), .2), np.full(len(RATES), 2.5))
    return CenterProfile(LocalProfile(base, np.full(3,.2), np.full(3,2.5)), np.full(8,.2), np.full(8,2.5))


def case(n=11):
    rng = np.random.default_rng(23)
    counts = rng.integers(155,257,n)
    counts[-1] = 11
    unit = rng.integers(65536,size=(counts.sum(),3))/65535.
    return Layout(unit,counts,np.array([-4.,-2.,-1.,9.,7.,8.]),profile())


def test_gradient_ownership_identity_and_group_power():
    net = RangeJSCC()
    data = case()
    sample = data.observe(10.,100,'cpu')
    losses,pred,z,fixed = sample.forward(net)
    assert torch.equal(fixed,z+sample.noise)
    torch.testing.assert_close(z.square().sum(1), z.new_full((len(z),),15.))
    losses['wire'].backward()
    for k,p in net.named_parameters():
        if not k.startswith('receiver.repair.'):
            assert p.grad is None
    assert net.receiver.repair[-1].weight.grad.norm()>0
    net.zero_grad(set_to_none=True)
    losses['point'].backward()
    for module in (net.sender,net.receiver.head,net.receiver.repair):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in module.parameters())
    with torch.no_grad():
        net.receiver.repair[-1].bias.add_(.3)
    net.zero_grad(set_to_none=True)
    finite=data.observe(None,100,'cpu')
    terms,pred,z,fixed=finite.forward(net)
    assert 'wire' not in terms and torch.equal(z,fixed)
    assert torch.equal(pred,finite.forward(net,repair=False)[1])
    terms['point'].backward()
    assert all(p.grad is None for p in net.receiver.repair.parameters())


@pytest.mark.parametrize('network', [RangeJSCC, CurveRangeJSCC])
@pytest.mark.parametrize('snr,width',[(None,4),(5.,16),(7.5,8),(10.,4),(15.,4)])
def test_inverse_and_waveform_are_matched(snr,width,network):
    data = case()
    seed=412
    obs=data.observe(snr,seed,'cpu',baseline=True)
    neural=network()
    for net in (None,neural):
        enc = partial(net.encode_group,tx_snr=snr if snr is not None else 10.) if net else None
        dec = net.decode_group if net else None
        payload,ledger=analog.send_geometry(data.profile,data.bands,data.counts,seed+19,snr,
                                            burst.repeat_level(width),range_encoder=enc)
        unit,end=analog.read_geometry(payload,0,data.profile,data.counts,burst.repeat_level(width),
                                      range_decoder=dec,pilot=obs.pilot)
        assert end==len(payload)==sum(ledger.values())
        if not net:
            size=len(payload)
            logs=obs.reference
        else:
            assert len(payload)==size
            logs=obs.forward(net)[1]
        actual=obs.xyz(logs).detach().numpy()
        expected=unit*obs.box.numpy()[3:]+obs.box.numpy()[:3]
        np.testing.assert_allclose(actual,expected,atol=2e-5)


def test_pages_do_not_cut_a_range_or_reweight_tail():
    data=case(200)
    assert data.windows>1
    full=data.observe(None,10,'cpu',baseline=True)
    windows=[data.observe(None,10,'cpu',i,baseline=True) for i in range(data.windows)]
    xyz=torch.cat([obs.xyz(obs.reference) for obs in windows])
    torch.testing.assert_close(xyz,full.xyz(full.reference))
    assert len(full.logs)==sum(len(obs.logs) for obs in windows)
    net=RangeJSCC()
    with torch.no_grad():
        decoded=torch.cat([obs.xyz(obs.forward(net)[1]) for obs in windows])
        torch.testing.assert_close(decoded,full.xyz(full.forward(net)[1]),atol=1e-5,rtol=1e-5)


@pytest.mark.parametrize('network', [RangeJSCC, CurveRangeJSCC])
def test_versioned_header_independent_receiver_and_gain_selection(network):
    rng=np.random.default_rng(73)
    q=rng.integers(4,size=2047,dtype=np.uint8)
    ids,_,counts,schedules=frame.arrange(q)
    coords=rng.random((len(ids),3))
    net=network()
    pp=profile()
    codec=analog.GainCodec(np.zeros(3),np.full(3,.4))
    gain=burst.gain_observations(codec,np.ones((len(counts),3)),42,10.)
    geo,lg=analog.send_geometry(pp,analyze(coords,counts),counts,11,10.,None,
                                range_encoder=partial(net.encode_group,tx_snr=10.))
    bounds=analog.send_world(np.array([0.,0.,0.,1.,1.,1.]),19,10.)
    args=(counts,schedules,q[ids],np.ones((len(ids),48),np.complex64),gain,bounds,geo,lg,4,2)
    wire,ledger=burst.transmit(*args,neural_ranges=True,range_slot=net.slot)
    assert frame.BOOT.size==frame.RANGE_BOOT.size
    assert ledger==burst.transmit(*args)[1]
    with pytest.raises(ValueError):
        burst.receive(wire,pp,codec)
    wire[:len(SYNC)]=analog.observed(SYNC,17,10.)
    with pytest.raises(ValueError, match='range model'):
        burst.receive(wire,pp,codec,range_decoder=net.decode_group,range_slot=3-net.slot)
    rec=burst.receive(wire,pp,codec,range_decoder=net.decode_group,separate_gains=True,range_slot=net.slot)
    np.testing.assert_array_equal(rec.scene.tiers,q[ids])
    np.testing.assert_array_equal(rec.scene.counts,counts)
    expected=.5*(codec.estimate(gain[:,0,:1],0,rec.power)+codec.estimate(gain[:,0,1:],0,rec.power))
    np.testing.assert_allclose(rec.scene.gains[:,0],np.exp2(expected),rtol=1e-6)
    empty=frame.framing([],[],[],4,2,neural_ranges=True)
    assert not len(burst.receive(empty,pp,codec,range_decoder=net.decode_group).scene.tiers)
    with pytest.raises(ValueError):
        frame.parse_frame(empty)
    with pytest.raises(ValueError):
        frame.parse_frame(frame.framing([],[],[],4,2),neural_ranges=True)


def test_balanced_schedule_and_unique_draws():
    layouts={(s,t):SimpleNamespace(windows=17) for s in ['truck','playroom'] for t in range(4)}
    a=make_schedule(layouts,42,50)
    assert len(a)==2000 and len(set(v[3] for v in a))==2000
    assert sum(x[2] is not None for x in a)==1600
    for start in range(0,len(a),40):
        assert len(set(x[:3] for x in a[start:start+40]))==40


@pytest.mark.parametrize('network', [RangeJSCC, CurveRangeJSCC])
def test_finite_visit_does_not_apply_repair_momentum_and_errors_are_reproducible(network):
    net = network()
    layout = case()
    train = layout.observe(10., 1, 'cpu')
    finite = layout.observe(None, 2, 'cpu')
    weights = calibrate(net, [train])
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=0.)
    record = update(net, opt, train, weights)
    assert record['wire_gradient_ratio'] == pytest.approx(.1, rel=1e-4)
    before = [p.detach().clone() for p in net.receiver.repair.parameters()]
    record = update(net, opt, finite, weights)
    assert record['wire_gradient_ratio'] is None
    assert all(torch.equal(p,q) for p,q in zip(before, net.receiver.repair.parameters()))
    assert clean_range_errors(train, net) == clean_range_errors(finite, net)


@pytest.mark.parametrize('network', [RangeJSCC, CurveRangeJSCC])
def test_group_length_and_level_tails_agree_with_clean_physical_receiver(network):
    net = network()
    pp = profile()
    for count in (1, 2, 7, 8, 9, 19):
        counts = np.array([count])
        bands = analyze(np.linspace(0,1,count*3).reshape(count,3),counts)
        wire, ledger = analog.send_geometry(pp,bands,counts,1,None,None,
                                           range_encoder=partial(net.encode_group, tx_snr=10.))
        result, end = analog.read_geometry(wire,0,pp,counts,None,range_decoder=net.decode_group,pilot=0.)
        assert np.isfinite(result).all() and end == sum(ledger.values())
        assert result.shape == (count,3)


def test_curve_warm_start_continuous_inverse_and_equal_axis_power():
    torch.manual_seed(25)
    net = CurveRangeJSCC()
    logs = torch.rand(1024, 3) * 16.
    logs[0] = torch.tensor([0., 8., 16.])
    levels = torch.randint(3, 10, (len(logs),))
    lengths = torch.randint(1, 33, (len(logs),)).float()
    reference = analog.phase(logs.numpy().astype(float) / 8. - 1., analog.RANGE_FREQ)
    with torch.no_grad():
        z = net.sender(logs, levels, lengths, 10.)
        np.testing.assert_allclose(z.numpy(), reference.view(np.float32).reshape(len(logs), 30), atol=6e-6)
        for layer in (net.sender.rate, net.sender.energy):
            layer[-1].weight.normal_(0., .3)
        remote = CurveRangeJSCC()
        remote.load_state_dict(net.state_dict())
        for snr in (5., 7.5, 10., 15., None):
            z = net.sender(logs, levels, lengths, snr)
            energy = z.reshape(len(logs), 3, 10).square().sum(2)
            torch.testing.assert_close(energy, torch.full_like(energy, 5.))
            # No transmitted SNR, clean logs or phase indices at the receiving side.
            pred, restored, _ = remote.receiver(z, levels, lengths, 0.)
            assert torch.equal(z, restored)
            torch.testing.assert_close(pred, logs, atol=2.e-6, rtol=0.)
            swapped = net.sender(logs.flip(1), levels, lengths, snr)
            torch.testing.assert_close(swapped.reshape(-1, 3, 10), z.reshape(-1, 3, 10).flip(1))


def test_curve_task_updates_both_networks_but_codeword_target_updates_only_repair():
    net = CurveRangeJSCC()
    sample = case().observe(10., 12, 'cpu')
    terms, _, _, _ = sample.forward(net)
    terms['wire'].backward()
    for name, parameter in net.named_parameters():
        if not name.startswith('receiver.repair.'):
            assert parameter.grad is None
    net.zero_grad(set_to_none=True)
    terms['point'].backward()
    for module in (net.sender.energy, net.sender.rate, net.receiver.repair):
        assert torch.isfinite(module[-1].weight.grad).all()
        assert module[-1].weight.grad.norm() > 0


def test_curve_increment_includes_upper_boundary_and_empty_payload():
    net = CurveRangeJSCC()
    for n in (0, 3):
        sample = SimpleNamespace(logs=torch.full((n, 3), 16.), levels=torch.full((n,), 4),
                                 lengths=torch.full((n,), 32.))
        result = clean_range_errors(sample, net)['increment']
        assert result['count'] == n * 3
        assert result['reverse'] == result['flat'] == 0
