from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.center_detail import reconstruct
from gaussian_jscc.center_link import subcenters
from gaussian_jscc.pair_frame import source_order
from gaussian_jscc.receiver_risk_experiment import upper_batch
from gaussian_jscc.receiver_world_risk import (WorldCorrection,correction_metrics,leaf_paths,
                                                world_correction)
from gaussian_jscc.sibling_position_channel import band_rows,tree_sizes


@pytest.mark.parametrize('sizes',[[7],[5,3,1],[256,256,128,3],[1,13,71,129,231,245,200,7]])
def test_differentiable_paths_match_inverse_and_exact_world_positions(sizes):
    counts = np.array(sizes)
    n = counts.sum()
    lengths = band_rows(counts)[:8]
    roots = (len(tree_sizes(counts)[0])+31)//32
    rng = np.random.default_rng(427)
    groups = rng.random((roots,3))
    bounds = np.array([-8.,1.,12.,5.,.7,130.])
    truth = rng.random((n,3))*bounds[3:]+bounds[:3]
    units = [torch.from_numpy(rng.uniform(.0002,.1,(m,3))) for m in lengths]
    candidates = torch.from_numpy(rng.random((3*sum(lengths),4)))
    receiver = world_correction(counts,units,candidates,groups,bounds,truth)
    for k in range(4):
        bands = [((2*v-1)*s).numpy()
                 for v,s in zip(candidates[:,k].reshape(-1,3).split(lengths),units)]
        expected = reconstruct(groups,bands,counts)*bounds[3:]+bounds[:3]-truth
        actual = receiver.errors(candidates[:,k]-candidates[:,0])
        np.testing.assert_allclose(actual.numpy(),expected,atol=1.e-12,rtol=0.)
    ratio,harm = receiver.losses(torch.zeros_like(candidates[:,0]))
    assert ratio.item()==pytest.approx(1.)
    assert harm.item()==0.


def test_one_unpaired_child_passes_through_and_parent_gradient_covers_both_sides():
    rows,w = leaf_paths(np.array([8,1]))
    assert w[-1,:3].abs().sum()==0
    assert rows[0,3]==rows[-1,3]
    assert w[0,3]==.5 and w[-1,3]==-.5
    # The upper split treats two group roots equally, even for an 8:1 leaf count.
    shape = (int(rows.max())+1,3)
    x = WorldCorrection(rows,w,torch.ones(shape),torch.zeros(9,3),torch.tensor(1.))
    delta = torch.zeros(shape,requires_grad=True)
    x.errors(delta).sum().backward()
    assert delta.grad[rows[0,3],0].item()==pytest.approx(3.5)


def test_spatial_loss_gradient_and_subtree_minibatches():
    torch.manual_seed(8)
    rows,w = leaf_paths(np.array([256,256,11]))
    n = int(rows.max())+1
    world = WorldCorrection(rows,w,torch.rand(n,3,dtype=torch.double),
                            torch.randn(len(rows),3,dtype=torch.double),torch.tensor(1.))
    dx = torch.randn(n,3,dtype=torch.double,requires_grad=True)
    ids,sub = world.subset(256,512)
    torch.testing.assert_close(world.errors(dx)[256:512],sub.errors(dx[ids]))
    assert not torch.isin(ids,world.subset(0,256)[0]).any()
    loss = sum(world.losses(dx))
    (g,) = torch.autograd.grad(loss,dx)
    v = torch.randn_like(dx)
    eps = 1.e-7
    numerical = (sum(world.losses(dx+eps*v))-sum(world.losses(dx-eps*v)))/(2*eps)
    torch.testing.assert_close((g*v).sum(),numerical,rtol=1.e-6,atol=1.e-7)


def test_averaging_cannot_cancel_harm_and_benefit():
    rows = torch.tensor([[0],[1]])
    x = WorldCorrection(rows,torch.ones(2,1),torch.ones(2,3),
                        torch.tensor([[1.,0,0],[0,0,0]]),torch.tensor(.5))
    shift = torch.tensor([[-1.,0,0],[1.,0,0]])
    ratio,harm = x.losses(shift)
    assert (ratio.item(),harm.item())==(1.,1.)
    r = correction_metrics(x.reference.numpy(),x.errors(shift).numpy())
    assert r['harm_sum']==r['improvement_sum']==1.
    assert r['harm_ratio']==1. and r['worst_point']==1
    assert x.losses(-x.reference)[1].item()==0.


def test_window_upper_geometry_reproduces_the_public_mixed_layout():
    rng = np.random.default_rng(54)
    grid = rng.integers(0,65536,(2581,3))
    q = rng.integers(0,4,len(grid))
    q[256:512] = 0
    q[-21:] = 0
    q[-1] = 2
    ids,_,counts = source_order(q)
    geom = SimpleNamespace(span=torch.ones(3),lower=torch.zeros(3))
    batch = upper_batch(grid[ids]/65535.,counts,geom)
    expected,pages,mass = subcenters(grid,q)
    torch.testing.assert_close(batch[0],expected)
    torch.testing.assert_close(batch[4],mass.float())
    assert torch.equal(batch[1].valid.sum(1),(pages+31)//32)
