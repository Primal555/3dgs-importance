import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.center_jscc import CenterJSCC
from gaussian_jscc.center_link import Section, pilot, send, transmit
from gaussian_jscc.center_refinement import (Estimate, Neighborhood, PREFIXES, Reception, Refinement,
                                              channel, edges)
from gaussian_jscc.center_reliability import Reliability, evidence
from gaussian_jscc.center_screen import aggregate, camera_metrics, distortions, point_metrics
from gaussian_jscc.center_screen_experiment import link, objective
from gaussian_jscc.range_curve import CurveRangeJSCC


def camera():
    return SimpleNamespace(rotation=np.eye(3), translation=np.zeros(3), focal=np.array([100., 120.]),
                           principal=np.array([50., 50.]), image_width=100, image_height=100)


def test_projected_translation_and_oriented_footprint():
    cam = camera()
    xyz = torch.tensor([[.2, .1, 2.], [0., 0., -.3], [22., 0., 1.]], dtype=torch.double)
    factor = torch.diag(xyz.new_tensor([.1, .05, .01])).expand(3, 3, 3)
    ids, p, s = camera_metrics(xyz, factor, cam)
    assert ids.tolist() == [0]
    def project(x):
        return torch.as_tensor(cam.focal)*x[:2]/x[2]
    j = torch.autograd.functional.jacobian(project, xyz[0])
    cov = j @ factor[0] @ factor[0].T @ j.T + .3*torch.eye(2, dtype=xyz.dtype)
    torch.testing.assert_close(p[0], j.T @ j)
    torch.testing.assert_close(s[0], j.T @ torch.linalg.solve(cov, j))
    assert p[0,0,2] != 0


def test_size_weights_and_point_membership():
    raw = torch.zeros(3, 11)
    raw[:, 2], raw[:, 7] = 2., 1.
    raw[0, 4:7] = -3.
    points = point_metrics(raw, dict(view=camera()))
    assert points[0,1,0,0] > points[1,1,0,0]
    counts = torch.tensor([2,1])
    matrix = aggregate(points, np.array([2,1,0]), counts)
    torch.testing.assert_close(matrix[0], points[1]+points[2])
    torch.testing.assert_close(matrix[1], points[0])
    delta = torch.tensor([[.3, .4, .1], [.4, .4, -.2]], requires_grad=True)
    errors = distortions(delta, counts.float(), matrix)
    torch.testing.assert_close(errors[:,0], delta.square().sum(-1)*counts/1.5)
    errors.sum().backward()
    assert torch.isfinite(delta.grad).all()


def test_supervision_does_not_change_frozen_reception_and_has_gradients():
    torch.manual_seed(21)
    net, ranges, head = CenterJSCC(), CurveRangeJSCC().requires_grad_(False), Reliability()
    x = torch.rand(2, 4, 3)
    page = Section(torch.tensor([128, 44]))
    n = int(page.valid.sum())
    batch = (x, page, torch.ones(3), torch.zeros(3), torch.ones(n), torch.eye(3).expand(n,2,3,3))
    pred, _, wave = link(net, ranges, head, batch, 8., 17, return_wave=True)
    with torch.no_grad():
        tables = net.tables()
        tx = transmit(net, ranges, page, x, tables, 8.)
        assert torch.equal(wave, send(page, tx, 'joint', 9, True, 17, 8.))
        expected = evidence(net, ranges, page, tables, wave, pilot(x,17,8.), 9).fuse(head)[0]
        assert torch.equal(pred, expected)
    objective(pred, batch, 3).backward()
    for sub in (net.root, net.delta, net.absolute, head):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                   for p in sub.parameters())
    assert all(p.grad is None for p in ranges.parameters())


@pytest.mark.parametrize('joint', [False, True])
def test_prefix_power_paired_noise_and_blind_receiver(joint):
    torch.manual_seed(44)
    model = Refinement(joint, 128)
    if joint:
        torch.nn.init.normal_(model.allocator[-1].weight, std=.4)
    receiver = copy.deepcopy(model).requires_grad_(False)
    source = torch.rand(9, 3)
    source[0] = torch.tensor([0., 1., .5])
    span = torch.tensor([2., 5., 1.])
    table = model.curve.dictionary()
    coarse = source + .0002*torch.randn_like(source)
    rx = Reception(coarse, coarse, coarse, span*1.001, .1)
    encoded = model.encode(source, table, span, .1)
    previous = None
    for k in PREFIXES:
        wave = channel(model, source, span, 10., 42, k, table)
        assert wave.shape == (3*k*len(source), 2)
        clean = encoded[..., :2*k]
        torch.testing.assert_close(clean.square().sum((1,2)), torch.full((len(source),), float(3*k)))
        obs = wave.view(len(source),3,-1)
        if previous is not None:
            assert torch.equal(previous, obs[..., :previous.shape[-1]])
        previous = obs
        decoded = receiver.decode(obs, receiver.curve.dictionary(), rx)
        assert decoded.center.isfinite().all() and decoded.sigma.isfinite().all()
        assert torch.all((decoded.center >= 0) & (decoded.center <= 1.000001))
    (decoded.center-source).square().sum().backward()
    assert model.curve.map[-1].weight.grad.abs().sum() > 0
    if joint:
        assert model.allocator[-1].weight.grad.abs().sum() > 0
        ix = [2, 0, 1]
        permuted = model.encode(source[:,ix], table, span[ix], .1)
        torch.testing.assert_close(permuted, encoded[:,ix])
    with pytest.raises(ValueError):
        receiver.decode(obs[:,:,:-1], receiver.curve.dictionary(), rx)


@pytest.mark.parametrize('factor', [1, 4])
@torch.no_grad()
def test_center_quadrature_keeps_original_window_and_wave(factor):
    torch.manual_seed(794)
    model = Refinement(intervals=128)
    table = model.curve.dictionary()
    x = torch.tensor([[0., .282, 1.], [.371, .512, .997]])
    span = torch.tensor([12., 2., 45.])
    coarse = x + .00061
    rx = Reception(coarse, coarse, coarse, span, .1)
    signal = channel(model, x, span, 10., 123, 6, table)
    assert not model.dense_grid
    model.dense_grid = factor == 4
    assert torch.equal(channel(model, x, span, 10., 123, 6, table), signal)
    wave = signal.view(len(x), 3, 12)
    pred = model.decode(wave, table, rx)
    scale = model.precision(torch.tensor([0., .1, 12/18])).clamp(-8., 8.).exp()
    for i in range(len(x)):
        for j in range(3):
            value = coarse[i, j]
            mid = round(512*float(value.clamp(0, 1)))
            lo, hi = max(mid-64, 0), min(mid+64, 512)
            grid = torch.linspace(lo/512, hi/512, (hi-lo)*factor+1)
            code = model.curve.encode(grid, table)[:, :12]
            score = (code*wave[i, j]).sum(-1)*20 - .5*scale*((grid-value)*4096).square()
            mass = score.softmax(0)
            torch.testing.assert_close(pred.center[i, j], (mass*grid).sum())
            torch.testing.assert_close(pred.peak[i, j], mass.max())


@pytest.mark.parametrize('n', [1, 3, 4, 5, 8, 17])
def test_neighbors_use_only_valid_children_and_external_pages(n):
    xyz, span = torch.rand(n, 3), torch.tensor([3., 5., 2.])
    rows = torch.arange(n)[:,None]
    for mode in ('tree','cross','full'):
        idx, mask = edges(xyz, span, mode)
        assert idx.max() < n and not ((rows == idx) & mask).any()
        if mode == 'cross':
            assert not ((rows//4 == idx//4) & mask).any()
        if mode == 'tree':
            assert not ((rows//4 != idx//4) & mask).any()
    result = Estimate(xyz, torch.full_like(xyz, .0001), torch.rand_like(xyz))
    rx = Reception(xyz, xyz, xyz, span, .1)
    graph = Neighborhood()
    assert torch.equal(graph(result, rx, 9), xyz)
    torch.nn.init.constant_(graph.message[-1].bias, 1.)
    assert torch.equal(graph(result, rx, 9, 'off'), xyz)
    if n == 1:
        assert torch.equal(graph(result, rx, 9), xyz)
    else:
        assert not torch.equal(graph(result, rx, 9), xyz)
    rx.power = 0.
    assert torch.equal(graph(result, rx, 9), xyz)
    model = Refinement(intervals=128)
    assert torch.equal(model.decode(torch.rand(n,3,6), model.curve.dictionary(), rx).center, xyz)
