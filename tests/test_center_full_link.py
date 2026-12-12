import copy

import numpy as np
import pytest
import torch

from gaussian_jscc import pair_analog, pair_frame, sibling_position_channel
from gaussian_jscc.center_detail import detail_network, receive_details, reconstruct, transmit_details
from gaussian_jscc.center_full_link import (attribute_observations, gain_decode, gain_signal, geometry,
                                             received_scene, world_decode, world_signal)
from gaussian_jscc.center_full_render import costs
from gaussian_jscc.center_jscc import CenterJSCC
from gaussian_jscc.center_link import Section, subcenters
from gaussian_jscc.center_reliability import Reliability
from gaussian_jscc.pair_frame import source_order
from gaussian_jscc.range_curve import CurveRangeJSCC
from gaussian_jscc.sibling_position_channel import RATES, analyze


@pytest.fixture
def link():
    torch.manual_seed(42)
    return CenterJSCC(), CurveRangeJSCC(), detail_network()


@pytest.mark.parametrize('n', [1, 13, 255, 1025, 3777])
def test_levels_invert_same_cloud_with_binary_tails(n):
    rng = np.random.default_rng(19)
    grid = rng.integers(65536, size=(n,3))
    q = rng.integers(4, size=n, dtype=np.uint8)
    q[-1] = 3
    ids, _, counts = source_order(q)
    exact = grid[ids]/65535.
    centers, sizes, _ = subcenters(grid,q)
    low = analyze(exact, counts)[:8]
    result = reconstruct(centers[Section(sizes).valid].numpy(), low, counts)
    np.testing.assert_allclose(result, exact, atol=1.e-7, rtol=0.)


def test_neural_lower_levels_and_ranges_only(link, monkeypatch):
    _, ranges, net = link
    def reject(*args, **kwargs):
        raise AssertionError('unexpected legacy payload')
    for module, names in ((pair_frame, ('signal','arrange','framing')),
                          (pair_analog, ('send_world','send_geometry','phase','_encode','_fit_phase')),
                          (sibling_position_channel, ('_encode','_decode'))):
        for name in names:
            monkeypatch.setattr(module, name, reject)
    counts = np.array([256,241,102,179,7])
    unit = np.random.default_rng(18).random((counts.sum(),3))
    bands = analyze(unit,counts)[:8]
    wire = transmit_details(net,ranges,bands,counts,None,901)
    expected = sum(3*len(v)*RATES[j] + 15*(np.count_nonzero(counts//(2<<j)) if j<3 else (len(v)+31)//32)
                   for j,v in enumerate(bands))
    assert len(wire) == expected
    assert wire.square().sum().item() == pytest.approx(expected,rel=2.e-6)
    recovered = receive_details(copy.deepcopy(net),copy.deepcopy(ranges),wire,counts,0.)
    for u,v in zip(bands,recovered):
        np.testing.assert_allclose(u,v,atol=1.e-5,rtol=0.)
    for wrong in (wire[:-1], torch.cat((wire,wire[:1]))):
        with pytest.raises(ValueError):
            receive_details(net,ranges,wrong,counts,0.)


def test_full_cloud_receivers_frame_and_cost(link):
    net, _, lower = link
    bounds = np.array([-82.5,-27.,-89.,126.,34.5,134.4],np.float32)
    table = net.root.dictionary()
    wave = world_signal(bounds,net.root,table,75,None)
    assert wave.numel()//2 == 864
    np.testing.assert_allclose(world_decode(wave,net.root,table,0.),bounds,atol=1.e-5,rtol=0.)
    gains = torch.tensor([[.85,1.2,1.3],[1.,.65,.5]])
    table = lower[0].dictionary()
    y = gain_signal(gains,lower[0],table,61,None)
    np.testing.assert_allclose(gain_decode(y,lower[0],table,0.),gains,atol=1.e-5)
    rng = np.random.default_rng(123)
    grid = rng.integers(65536,size=(1603,3))
    q = rng.integers(4,size=len(grid))
    positions, fields, power = geometry(grid,q,bounds,link,copy.deepcopy(link),Reliability(),None,83)
    assert power == 0. and costs(fields,'xyz16') is None and costs(fields,'ideal_upper') is None
    assert costs(fields,'three_checked')-costs(fields,'two_original') == fields['third']
    for unit,frame in positions.values():
        np.testing.assert_allclose(unit,positions['xyz16'][0],atol=1.e-5,rtol=0.)
        np.testing.assert_allclose(frame,bounds,atol=1.e-5,rtol=0.)


def test_prefix_mask_and_attribute_pairing():
    q = np.array([2,1,0,3], np.uint8)
    ids, _, counts = source_order(q)
    clean = np.ones((len(ids),48),np.complex64)
    z, uses = attribute_observations(clean,ids,len(q),q[ids],71,10.)
    assert uses == 80
    expected = 1+sibling_position_channel.complex_noise((4,48),102,10.)[ids]
    for i,k in enumerate(np.array([0,8,24,48])[q[ids]]):
        np.testing.assert_array_equal(z[i,:k],expected[i,:k])
        assert not z[i,k:].any()
    with pytest.raises(ValueError):
        received_scene(np.zeros((1,3)),np.ones(6),np.ones((1,3)),counts,q[ids],z)
