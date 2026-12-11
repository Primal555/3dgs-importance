import numpy as np
import pytest

from gaussian_jscc import pair_analog as analog, pair_burst as burst, pair_frame as frame
from gaussian_jscc.sibling_center_positions import CenterProfile
from gaussian_jscc.sibling_control import SYNC
from gaussian_jscc.sibling_local_positions import LocalProfile
from gaussian_jscc.sibling_position_channel import RATES, PositionProfile, analyze, complex_noise


def profile():
    base = PositionProfile(np.full((len(RATES), 3), .2), np.full(len(RATES), 2.5))
    return CenterProfile(LocalProfile(base, np.full(3,.2), np.full(3,2.5)), np.full(8,.2), np.full(8,2.5))


def test_layout_uses_only_signalled_lane_lengths_and_keeps_the_original_leaf_pairs():
    rng = np.random.default_rng(7343)
    q = rng.integers(4,size=5111,dtype=np.uint8)
    q[:256]=0
    q[256:512]=0
    q[256]=3
    q[512:768]=1
    q[768:1024]=3
    for tiers in (q,np.array([2]*5),np.array([3,1,1,3,1]),np.array([3]),np.array([0])):
        ids, blocks, counts, schedules = frame.arrange(tiers)
        decoded = [frame.read_schedule(s,counts[first:first+frame.TILE])
                   for s,first in zip(schedules,range(0,len(counts),frame.TILE))]
        if len(ids):
            np.testing.assert_array_equal(np.concatenate(decoded),tiers[ids])
        active = np.flatnonzero(tiers)
        for off,n in frame.chunks(counts):
            def pair_set(vec):
                return {tuple(sorted(p)) for p in vec[off:off+2*(n//2)].reshape(-1,2)}
            assert pair_set(ids)==pair_set(active)
            np.testing.assert_array_equal(np.sort(ids[off:off+n]),active[off:off+n])
        assert np.all(counts>0) and len(np.unique(blocks))==len(counts)


def test_trial_decoder_needs_only_the_burst_and_local_erasures_preserve_base_and_other_tiles():
    rng=np.random.default_rng(5540)
    q=rng.integers(4,size=256*12-9,dtype=np.uint8)
    ids,_,counts,schedules=frame.arrange(q)
    truth=q[ids]
    pos=rng.integers(65536,size=(len(ids),3))/65535.
    bounds=np.array([-52.4,-8.2,6.3,112.,8.1,11.],np.float32)
    codec=analog.GainCodec(np.zeros(3),np.full(3,.4))
    gains=np.exp2(rng.normal(0,.3,size=(len(counts),3)))
    observations=burst.gain_observations(codec,gains,51,None)
    attr=complex_noise((len(ids),48),74,0)
    pp=profile()
    for width,copies in [(4,1),(8,2),(16,2)]:
        xyz,gled=analog.send_geometry(pp,analyze(pos,counts),counts,74,None,burst.repeat_level(width))
        wire,ledger=burst.transmit(counts,schedules,truth,attr,observations,analog.send_world(bounds,3,None),
                                   xyz,gled,width,copies)
        rec=burst.receive(wire,pp,codec)
        assert sum(ledger.values())==len(wire) and all(rec.valid)
        np.testing.assert_array_equal(rec.scene.tiers,truth)
        np.testing.assert_allclose(rec.scene.unit,pos,atol=2e-6)
        np.testing.assert_allclose(rec.scene.bounds,bounds,rtol=2e-6)
        for k in range(3):
            mask=burst.maxima(counts,truth)>k
            np.testing.assert_allclose(rec.scene.gains[mask,k],gains[mask,k],rtol=2e-6)
        # Change a physical symbol selection, retaining correct symbol timing. Only the first tile loses enhancements.
        _,off=frame.read_signal(wire,len(SYNC),frame.BOOT.size,16,-2)
        _,off=frame.read_signal(wire,off,len(counts)+4*len(schedules),width,-1)
        wire[off:off+width] *= -1
        bad=burst.receive(wire,pp,codec)
        assert bad.valid==[False,True]
        cut=sum(counts[:frame.TILE])
        np.testing.assert_array_equal(bad.scene.tiers[:cut],1)
        np.testing.assert_array_equal(bad.scene.attributes[:cut,:8],attr[:cut,:8])
        np.testing.assert_array_equal(bad.scene.attributes[cut:],rec.scene.attributes[cut:])
        with pytest.raises(ValueError):
            burst.receive(wire[:-1],pp,codec)


def test_two_noisy_observations_improve_calibrated_gain_estimates():
    rng=np.random.default_rng(445)
    prior=analog.GainCodec.fit(np.exp2(rng.normal(0,.3,(1024,3))),np.full(1024,3))
    truth=rng.normal(0,.3,(2000,3))
    obs=burst.gain_observations(prior,np.exp2(truth),971,7.5)
    single=prior.estimate(obs[:,0,:1],0,10**-.75)
    double=prior.estimate(obs[:,0],0,10**-.75)
    assert np.mean((double-truth[:,0])**2)<np.mean((single-truth[:,0])**2)
    assert .95 < np.mean(abs(obs[:,0,0]-obs[:,0,1])**2)/(2*10**-.75) < 1.05
    from types import SimpleNamespace
    counts = np.full(len(truth),2)
    scene = SimpleNamespace(counts=counts,tiers=np.tile([1,3],len(truth)))
    received = burst.Reception(scene,[True],obs,10**-.75*1.4,2)
    assert abs(burst.gain_noise_from_repeats(received)/10**-.75-1)<.04
    received.copies=1
    with pytest.raises(ValueError,match='two'):
        burst.gain_noise_from_repeats(received)


def test_empty_scene_only_emits_the_common_bootstrap():
    ids, _, counts, schedules = frame.arrange(np.zeros(1024,np.uint8))
    wire, ledger = burst.transmit(counts,schedules,ids,np.empty((0,48),np.complex64),
                                  np.empty((0,3,2),np.complex64),None,None,{},4,2)
    assert len(wire)==len(SYNC)+frame.signal_size(frame.BOOT.size+4,16)==sum(ledger.values())
    assert ledger['world']==ledger['range']==ledger['gain']==0
    assert burst.receive(wire,None,None).scene.unit.shape==(0,3)
    with pytest.raises(ValueError,match='trailing'):
        burst.receive(np.r_[wire,wire],None,None)
