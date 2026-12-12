import numpy as np
import pytest
import torch

from gaussian_jscc.center_detail import transmit_details
from gaussian_jscc.center_screen_render import combine_gains, setup
from gaussian_jscc.detail_reliability import DetailContext,resolve_details
from gaussian_jscc.detail_reliability_experiment import scale_decode
from gaussian_jscc.geometry_reliability import ScaleContext
from gaussian_jscc.geometry_rounds import RangeEvidence,detail_heads,detail_rounds,range_round
from gaussian_jscc.lower_jscc import network,supplement
from gaussian_jscc.lower_precision import ScalePrecision
from gaussian_jscc.observation_reliability import ObservationTrust,choices,decode_trust
from gaussian_jscc.observation_trust_experiment import rank_targets
from gaussian_jscc.range_curve import CurveRangeJSCC
from gaussian_jscc.sibling_position_channel import analyze,band_rows
from gaussian_jscc.tree_reliability import TreePrior,decode_tree,relatives,tree_features


def test_gain_estimator_keeps_average_and_physical_power_separate():
    torch.manual_seed(1)
    signal = torch.randn(6000,3,4)
    copies = [signal+.25*torch.randn_like(signal) for _ in range(3)]
    archived,p0 = combine_gains(copies,.2)
    current,p = combine_gains(copies,.2,noise_from_gains=True)
    assert p0==.2 and p==pytest.approx(.125,rel=.02)
    expected = 2*torch.stack(copies).double().var(0,unbiased=True).mean()
    assert p==pytest.approx(float(expected),abs=1.e-12)
    assert torch.equal(archived,current)
    assert torch.equal(current,(copies[0]+copies[1]+copies[2])/3.)
    assert 2*(current-signal).square().mean().item()==pytest.approx(p/3.,rel=.02)
    assert combine_gains([signal,signal],.2,noise_from_gains=True)[1]==0.
    with pytest.raises(ValueError):
        combine_gains([signal],.2,noise_from_gains=True)
    with pytest.raises(ValueError):
        combine_gains([signal,signal[:2]],.2,noise_from_gains=True)
    with pytest.raises(ValueError):
        combine_gains([signal[:0],signal[:0]],.2,noise_from_gains=True)
    with pytest.raises(ValueError):
        setup(None,None,1,8,gain_rounds=3,gain_code=object(),noise_from_gains=True)


def test_actual_tree_handles_tails_and_separate_roots():
    ids,side = relatives(np.array([5,3,1]))
    assert ids[0].tolist()==[3,4,1,-1,-1]
    assert ids[2].tolist()==[5,6,-1,-1,-1]
    assert ids[5].tolist()==[6,7,4,2,-1]
    assert ids[7].tolist()==[-1,-1,-1,6,-1]
    assert side[:3].tolist()==[0,1,0]
    for counts in ([256,256],[7,128,31,55,1],[8],[1]):
        ids,_ = relatives(np.array(counts))
        assert len(ids)==sum(band_rows(np.array(counts))[:8])
        assert not (ids==torch.arange(len(ids))[:,None]).any()
        for i,(p,g,s,l,r) in enumerate(ids.tolist()):
            if p>=0:
                assert p>i and i in ids[p,3:].tolist() and ids[p,0]==g
            if s>=0:
                assert ids[s,2]==i and ids[s,0]==p
    ids,_ = relatives(np.array([256,256]))
    assert (ids[:,0]<0).sum()==2


def test_tree_information_cannot_include_query_or_cross_page():
    counts = np.array([256,256])
    sizes = band_rows(counts)[:8]
    raw = [torch.rand(n,3,3) for n in sizes]
    scales = [torch.rand(n,3)*12 for n in sizes]
    a = tree_features(raw,scales,counts)
    raw[1][0].add_(3.)
    b = tree_features(raw,scales,counts)
    assert not torch.equal(a[0][0],b[0][0])
    torch.testing.assert_close(a[1][0],b[1][0])
    for u,v in zip(a,b):
        torch.testing.assert_close(u[len(u)//2:],v[len(v)//2:])


@pytest.mark.parametrize('counts', [np.array([256,201,71,33,1]),np.array([5,3,1])])
@torch.no_grad()
def test_replay_and_candidate_isolation(counts):
    torch.manual_seed(223)
    points = np.random.default_rng(24).random((sum(counts),3))
    values = analyze(points,counts)[:8]
    net = network()
    heads = detail_heads(net)
    ranges,scale,third = CurveRangeJSCC(),ScalePrecision(),RangeEvidence()
    wire = transmit_details(net,ranges,values,counts,7.,100)
    fine = supplement(scale,values,counts,3,7.,300)
    msg = range_round(third,values,counts,7.,400)
    extra = detail_rounds(net,heads,values,counts,7.,500,(1,)*8)
    prior = dict(mean=torch.full((8,3),14.),std=torch.ones(8,3))
    power = .195
    logs = scale_decode((ranges,scale,third,prior),wire,counts,fine,msg,power,ScaleContext())
    local,tree = DetailContext(),TreePrior()
    torch.nn.init.normal_(local.layers[-1].weight,std=.015)
    inputs = net,heads,wire,counts,extra,logs,power,local
    frozen = [t.clone() for t in (wire,fine,msg,*extra)]
    baseline = resolve_details(*inputs)['context']
    raw = decode_tree(*inputs,dict(local=None,tree=tree))
    router = ObservationTrust()
    actual = decode_trust(*inputs,tree,router,diagnostic=lambda *_:None)
    for result in (raw['local'],raw['tree'],actual['context'],actual['tree']):
        for old,new in zip(baseline,result):
            np.testing.assert_allclose(old,new,atol=5.e-6)
    assert all(torch.equal(x,y) for x,y in zip(frozen,(wire,fine,msg,*extra)))
    assert all(np.isfinite(x).all() for x in actual['trust'])


def test_router_and_relative_risk_labels():
    m = ObservationTrust()
    c = torch.tensor([[.1,.2,.5,.9],[.9,.2,.5,.1],[.5,.5,.5,.5]])
    y = torch.tensor([.11,.11,.5])
    a,b,winner,importance = rank_targets(c,y,torch.ones(3))
    assert torch.equal(winner.bool(),(c[:,a]-y[:,None]).abs()<(c[:,b]-y[:,None]).abs())
    assert not importance[2].any()
    pred,_,weights = m(torch.randn(3,28),c)
    assert torch.all((pred>=c.amin(1)) & (pred<=c.amax(1)))
    torch.testing.assert_close(weights.sum(1),torch.ones(3))
    control = TreePrior(local_only=True)
    torch.nn.init.normal_(control.net[-1].weight)
    x = torch.randn(16,67)
    copy = x.clone()
    copy[:,31:] += 1.
    torch.testing.assert_close(control(x),control(copy))


@torch.no_grad()
def test_withholding_last_description_changes_only_the_three_round_estimates():
    local,tree = DetailContext(),TreePrior()
    iq = torch.zeros(1,8)
    refs = torch.zeros(3,8)
    refs[:,-2] = torch.tensor([-1.,0.,1.])
    args = (refs,torch.tensor([0.,.5,1.]),torch.zeros(3),.1,local,tree,
            torch.zeros(1,67),torch.ones(1),0)
    _,baseline = choices(iq,*args)
    iq[:,-2] = 1.
    _,changed = choices(iq,*args)
    assert (changed[:,:3]>baseline[:,:3]).all()
    torch.testing.assert_close(changed[:,3],baseline[:,3])
