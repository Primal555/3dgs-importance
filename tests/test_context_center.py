"""中心精修的发送功率、分段配对、可微接收、实发账本和整场景复用。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.center_refinement import Reception, Refinement, channel
from gaussian_jscc.context_allocation import assess_layout
from gaussian_jscc.context_center import CenterTail, estimate, ledger, risk, tables, transmit
from gaussian_jscc.context_center_experiment import compare, split_pages
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_training import Visit
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


def test_page_split_and_ledger():
    a, b = split_pages(99, 1)
    assert len(a)+len(b) == 99 and not set((a//4).tolist()) & set((b//4).tolist())
    costs = dict(refinement=54, gain=6)
    assert ledger(costs, 3, 9, 81) == dict(refinement=81, gain=6)
    with pytest.raises(ValueError):
        ledger(costs, 3, 9, 54)


@pytest.mark.parametrize('k', [6, 9])
def test_center_tail(k):
    torch.set_num_threads(1)
    torch.manual_seed(31)
    fine = Refinement().requires_grad_(False)
    network = CenterTail()
    x, span = torch.rand(5, 3), torch.rand(3)
    rx = Reception(x+.0001, x+.0002, x+.00015, span, .1)
    lookup = tables(fine)
    z = transmit(fine, lookup[0], network, x, span, 10., 2345, k)
    old = channel(fine, x, span, 10., 2345, k, lookup[0]).reshape(len(x), 3, 2*k)
    assert torch.equal(z[..., :-6], old[..., :-6])
    torch.testing.assert_close(network(x).square().sum(-1), torch.full_like(x, 3.))
    pred, used = estimate(fine, lookup, network, x, span, rx, 10., 2345, k, batch=3)
    assert used == 3*k*len(x) and pred.isfinite().all()
    risk(pred, x).backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in network.parameters())
    assert all(p.grad is None for p in fine.parameters())


@torch.no_grad()
def test_exact_cost_and_render_order():
    torch.set_num_threads(1)
    scene, endpoints = build()
    attr = endpoints['native']
    scene.order = np.arange(len(scene.raw))
    model = OnlineGeometry().eval().requires_grad_(False)
    model.vector = VectorDisplacement(model).eval()
    spec = Visit('truck', 0, scene.blocks, 0, 102401, 10., ('a',))
    q = torch.arange(len(scene.raw)) % 4
    def measure(raw):
        assert raw.isfinite().all()
        return dict(source_psnr=float(raw[:, 1].mean()), photo_psnr=float(raw[:, 4].mean()),
                    source_mse=.1, structure_error=.02, photo_mse=.03, views=[dict(name='a')])
    row = assess_layout(model, attr, scene, q, 3, spec, 2, measure, CleanPhotoDistortion('mse_ssim', 1/3, 1.))
    result = compare(scene, q, spec, row, model, attr, SimpleNamespace(attribute_batch=2), measure,
                     tables(model.fine), CenterTail())
    arms = result['arms']
    assert arms['original']['fields'] == arms['learned6']['fields'] == arms['dense6']['fields']
    assert arms['learned9']['fields'] == arms['dense9']['fields']
    assert arms['learned9']['uses']-row['measured_uses'] == row['fields']['refinement']//2
