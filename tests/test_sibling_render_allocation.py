import hashlib

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from gaussian_jscc import sibling_render_allocation as a
from gaussian_jscc.sibling_blind_phase import BlindPhase, MAGNITUDES, PHASE_GRID
from gaussian_jscc.sibling_center_positions import CenterProfile, CenterRanges, pack_directory
from gaussian_jscc.sibling_control import LayoutWaveform, control_uses
from gaussian_jscc.sibling_delivery import make_directory, pack_attributes, receive
from gaussian_jscc.sibling_geometry import decode_layout, encode_layout
from gaussian_jscc.sibling_local_positions import LocalProfile, wrap_directory
from gaussian_jscc.sibling_position_channel import RATES, PositionProfile, analyze, band_rows, synthesize


def test_signed_displacement_gradient_matches_actual_subtree_motion():
    rng = np.random.default_rng(37)
    counts = np.array([13, 0, 5, 8])
    x = rng.random((counts.sum(), 3))
    directions = rng.normal(size=x.shape)
    bands = analyze(x, counts)
    grad = a.detail_gradients(directions, counts)
    for level in (1,2):
        for index in np.ndindex(bands[level].shape):
            shifted = [b.copy() for b in bands]
            shifted[level][index] += .001
            actual = ((synthesize(shifted, counts)-x)*directions).sum()/.001
            assert actual == pytest.approx(grad[level-1][index], abs=1e-10)


def test_exact_capped_templates_and_blind_pilot_round_trip():
    rng = np.random.default_rng(31)
    q = rng.integers(0,4,8193)
    q[256:512] = 0
    packet, ids = encode_layout(q)
    counts, tiers = decode_layout(packet)
    grid = rng.integers(0,65536,(len(ids),3))/65535.
    bands = analyze(grid, counts)
    ranges = CenterRanges.from_source(bands, counts)
    base = PositionProfile(np.full((len(RATES),3), .2),np.full(len(RATES),2.5))
    local = LocalProfile(base, np.full(3,.125),np.full(3,2.5))
    profile = CenterProfile(local,np.full(8,.125),np.full(8,2.6))
    blind_policy = BlindPhase(np.array([10,14]), np.ones((2,2,len(PHASE_GRID)))/len(PHASE_GRID),
                              np.array([[True,False],[False,True]]), np.zeros((2,2,len(MAGNITUDES))))
    cid = hashlib.sha256(b'test').hexdigest()
    span=np.array([5,9,7])
    base_dir=make_directory(packet, np.r_[[0,0,0],span], np.ones((len(counts),3)),cid,base,grid)
    attr=pack_attributes(np.ones((len(grid),48),np.complex64),tiers)
    cap=control_uses(len(wrap_directory(base_dir,ranges.fine,local,0)))+len(attr)
    cap+=sum(3*n*k for n,k in zip(band_rows(counts),RATES))+sum(np.count_nonzero(x) for x in ranges.fine.increments)-1500
    bank=a.TemplateBank(counts,ranges,span)
    control=LayoutWaveform()
    for blind in (None,blind_policy):
        choices=np.zeros(len(counts),np.uint8)
        proto=a.directory(base_dir,ranges,profile,cap,choices,blind)
        _,m=pack_directory(base_dir,ranges,profile,cap)
        limit, upper, n=a.budget(counts,ranges,cap,len(base_dir),m,len(proto),len(attr))
        choices=bank.select(rng.uniform(size=len(bank.block)),limit)
        payload=a.directory(base_dir,ranges,profile,cap,choices,blind)
        fine=bank.mask(choices,limit)
        assert sum(k[idx].sum() for k,idx in zip(fine[1:],bank.indices)) == limit
        with threadpool_limits(2):
            head=control.transmit(payload)
            geo=profile.transmit(bands,counts,ranges,(fine,upper),snr=10.,seed=9,noiseless=True,blind=blind)
            wire=np.r_[head,geo,attr]
            assert len(wire)==cap and len(geo)==n
            got=receive(wire,control,profile,cid,blind=blind)
            np.testing.assert_array_equal(grid,got.unit)
            if blind:
                with pytest.raises(ValueError,match='policy'):
                    receive(wire,control,profile,cid)
            assert a.pilot_noise(wire)==0
            wire[:32]+=.05j
            assert a.pilot_noise(wire)==pytest.approx(.0025,rel=1e-5)
            wire[len(head):len(head)+len(geo)] *= np.complex64(np.exp(.1j))
            got=receive(wire,control,profile,cid,blind=blind,allow_lossy_xyz=True)
            assert not got.exact_xyz16 and np.isfinite(got.unit).all()
            np.testing.assert_array_equal(got.tiers,tiers)
        for used in (0, len(bank.block)):
            masks=bank.mask(choices,used)
            assert sum(x[idx].sum() for x,idx in zip(masks[1:],bank.indices))==used


def test_continuous_calibration_and_conditional_pairing():
    from gaussian_jscc.sibling_blind_phase import fit_blind
    from gaussian_jscc.sibling_local_positions import LocalRanges
    from gaussian_jscc.sibling_render_experiment import paired_summary

    rng = np.random.default_rng(440)
    counts = np.array([256,192,228])
    bands = analyze(rng.random((counts.sum(),3)),counts)
    ranges = LocalRanges.from_source(bands, counts, split=True)
    base = PositionProfile(np.full((len(RATES),3), .2), np.full(len(RATES), 2.5))
    local = LocalProfile(base, np.full(3,.125), np.full(3,2.5))
    with threadpool_limits(2):
        policy, fit = fit_blind(local,bands,counts,ranges,440)
    assert len(set(fit['calibration_snr_db'])) == 16
    assert all(5 < v < 15 for v in fit['calibration_snr_db'])
    assert policy.repeat.shape == (2,2) and len(policy.fingerprint()) == 32
    rows = [dict(mode='awgn',snr=5.,seed=i,arm=name,delivered=ok,charged=100,
                 views=[dict(view='a',source_psnr=v,photo_psnr=v+1)])
            for i,name,ok,v in ((1,'render10',True,23),(1,'blind',False,24),
                                (2,'render10',True,23),(2,'blind',True,25))]
    result = paired_summary(rows,['a'])['5.0']
    assert result['blind']['delivered']==1 and result['blind']['total_sent']==200
    pair = result['blind_minus_render10']
    assert pair['delivered']['source_psnr_mean']==2
    assert pair['verified_directory_diagnostic_all']['source_psnr_mean']==1.5
