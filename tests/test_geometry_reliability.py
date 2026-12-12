import copy

import numpy as np
import pytest
import torch

from gaussian_jscc.center_detail import transmit_details
from gaussian_jscc.detail_reliability import DetailContext, peer_features, resolve_details
from gaussian_jscc.detail_reliability_experiment import scale_decode
from gaussian_jscc.geometry_reliability import (ScaleContext, estimates, individual_scores,
     range_features, robust_scores, variance_from_copies)
from gaussian_jscc.geometry_rounds import (RangeEvidence, detail_heads, detail_rounds,
     range_round, receive_scales, recover)
from gaussian_jscc.lower_jscc import network, supplement
from gaussian_jscc.lower_precision import ScalePrecision
from gaussian_jscc.range_curve import CurveRangeJSCC
from gaussian_jscc.sibling_position_channel import analyze


def test_repeat_disagreement_is_independent_of_common_signal():
    torch.manual_seed(9)
    noise = torch.randn(3, 8000, 3, 4)*.25
    signal = torch.randn_like(noise[0])
    assert variance_from_copies(noise+signal) == pytest.approx(.125,rel=.02)
    assert variance_from_copies(noise+signal) == pytest.approx(variance_from_copies(noise))
    assert variance_from_copies(signal.expand(3,-1,-1,-1)) == 0.
    with pytest.raises(ValueError):
        variance_from_copies(noise[:1])


def test_reliability_fusion_preserves_all_awgn_scores():
    torch.manual_seed(5)
    y = torch.randn(6,26)
    refs = torch.randn(30,26)
    widths = (10,6,10)
    scores = sum(individual_scores(y,refs,widths,.1))
    torch.testing.assert_close(scores.softmax(1),((y@refs.T)*20.).softmax(1),atol=1.e-5,rtol=1.e-5)
    assert torch.isfinite(robust_scores(y,refs,widths,.1)).all()
    mean,median = estimates(torch.tensor([[.4,.1,.5]]).log(),torch.tensor([0.,1.,2.]))
    assert mean.item()==pytest.approx(1.1)
    assert median.item()==1.


def test_peer_features_exclude_query_and_separate_incomplete_groups():
    torch.manual_seed(7)
    sizes = torch.tensor([3,2,1])
    logs = torch.rand(3,3)
    raw = torch.rand(6,3,3)
    raw[0:2,1,0] = .95
    first = peer_features(raw,sizes,logs,3,.2).view(6,3,-1)
    for i in range(6):
        for j in range(3):
            changed = raw.clone()
            changed[i,j] = torch.tensor([-1.,1.,1.])
            new = peer_features(changed,sizes,logs,3,.2).view(6,3,-1)
            torch.testing.assert_close(first[i,j],new[i,j])
            if i<3:
                torch.testing.assert_close(first[3:],new[3:])
            else:
                torch.testing.assert_close(first[:3],new[:3])


def test_scale_context_excludes_current_axis_and_other_levels():
    levels = torch.tensor([0,0,1,2,2])
    sizes = torch.full((len(levels),),5)
    prior = dict(mean=torch.zeros(8,3),std=torch.ones(8,3))
    x = torch.randn(5,3)
    a = range_features(x,x,levels,sizes,prior)[0].view(5,3,28)
    x[1,0] += 1.
    b = range_features(x,x,levels,sizes,prior)[0].view(5,3,28)
    torch.testing.assert_close(a[1,0],b[1,0])
    torch.testing.assert_close(a[2:],b[2:])
    assert not torch.equal(a[0],b[0])


@pytest.mark.parametrize('counts', [np.array([256, 200, 71, 33, 1]),np.array([5, 3, 1])])
@torch.no_grad()
def test_zero_initialized_receivers_reproduce_parent_from_same_iq(counts):
    src = np.random.default_rng(52).random((sum(counts),3))
    values = analyze(src,counts)[:8]
    net = network()
    heads = detail_heads(net)
    ranges, scale, third = CurveRangeJSCC(), ScalePrecision(), RangeEvidence()
    db, p = 7.3, .185
    wire = transmit_details(net,ranges,values,counts,db,16)
    fine = supplement(scale,values,counts,3,db,40)
    last = range_round(third,values,counts,db,48)
    extra = detail_rounds(net,heads,values,counts,db,100000000,(1,)*8)
    saved = [s.clone() for s in (wire,fine,last,*extra)]
    prior = dict(mean=torch.full((8,3),14.),std=torch.ones(8,3))
    original = receive_scales(ranges,scale,wire,counts,p,fine,last,third,prior=prior)
    baseline = recover(net,wire,counts,p,original,heads=heads,messages=extra,profile=(1,)*8)
    rnet,rheads,rr,rs,rt = copy.deepcopy((net,heads,ranges,scale,third))
    decoded = scale_decode((rr,rs,rt,prior),wire,counts,fine,last,p,ScaleContext())
    for a,b in zip(decoded,original):
        torch.testing.assert_close(a,b)
    candidates = resolve_details(rnet,rheads,wire,counts,extra,decoded,p,DetailContext(),audit=True)
    for name in ('context','original'):
        for a,b in zip(candidates[name],baseline):
            np.testing.assert_allclose(a,b,atol=5.e-6)
    for a,b in zip(saved,(wire,fine,last,*extra)):
        assert torch.equal(a,b)
    with pytest.raises(ValueError):
        resolve_details(rnet,rheads,wire,counts,extra[:1],decoded,p,DetailContext())
