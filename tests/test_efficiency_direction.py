import math

import pytest
import torch

from gaussian_jscc.block_direction import Segment
from gaussian_jscc.coordinated_direction import CONSISTENCY, FIXED
from gaussian_jscc.efficiency_capacity import cap_axis, constrained
from gaussian_jscc.efficiency_objective import (
    METRICS, EfficiencySamples, apply_decision, expected_loss, paired_errors, step_gradients, summary_grams)
from gaussian_jscc.efficient_direction import EfficientDirection, bounded_frame, mismatch
from gaussian_jscc.jacobian_axis import cost_terms, energy_parts, evaluate_terms, known_map
from gaussian_jscc.jacobian_axis_eval import designs
from gaussian_jscc.mean_direction_model import grouped
from gaussian_jscc.online_geometry_training import digest
from gaussian_jscc.progressive_power import ENDS, dense_segment, network, transform
from gaussian_jscc.progressive_power_cache import frozen_prefix
from gaussian_jscc.progressive_power_eval import direction_summary
from gaussian_jscc.progressive_power_training import start_plan


@pytest.mark.parametrize('angle', [30, 60, 90])
def test_cap_global_and_degenerate(angle):
    torch.manual_seed(826)
    m = torch.randn(15, 4, 4, dtype=torch.float64)
    m += m.mT.clone()
    m[0].zero_()
    m[1] = torch.diag(m.new_tensor([0, 3, 3, 0]))
    m[2] = torch.diag(m.new_tensor([0, 0, 3, 0]))
    m[2, 0, 1] = m[2, 1, 0] = .2
    u = cap_axis(m, angle)
    c = math.cos(math.radians(angle))
    assert (u[:, 0] >= c-1.e-10).all()
    torch.testing.assert_close(u.norm(dim=-1), torch.ones_like(u[:, 0]))
    candidates = torch.randn(32768, 3, dtype=m.dtype)
    candidates = candidates/candidates.norm(dim=-1, keepdim=True)
    x = torch.linspace(c, 1, len(candidates), dtype=m.dtype)[:, None]
    x[::2] = c
    pool = torch.cat((x, candidates*(1-x.square()).sqrt()), 1)
    best = torch.einsum('bi,nij,bj->nb', pool, m, pool).amax(1)
    value = torch.einsum('ni,nij,nj->n', u, m, u)
    assert (value+1.e-8 >= best).all()
    assert cap_axis(m[:0], angle).shape == (0, 4)


def test_nested_constraints_hold_q1_fixed():
    torch.manual_seed(42)
    d = 32
    r = 8
    base = torch.linalg.qr(torch.randn(d, d, dtype=torch.double)).Q
    u = base[:, :r].expand(2, 3, d, r).clone()
    terms = [torch.ones(2), torch.full((2,), 10.)]
    for _ in range(2):
        x = torch.randn(2, 3, d, d, dtype=torch.double)
        terms.append((x @ x.mT)*.001)
    valid = torch.tensor([[False, True, True], [True, False, True]])
    for angle in (30, 60, 90):
        v = constrained(terms, base, u, valid, angle)
        torch.testing.assert_close(v[~valid], u[~valid])
        a, b = evaluate_terms(terms, u)
        x, y = evaluate_terms(terms, v)
        assert (x*y <= a*b+1.e-8).all()
        torch.testing.assert_close(v.mT @ v, torch.eye(r, dtype=u.dtype).expand(2, 3, r, r))
        u = v
    for stage in (2, 3):
        modes = designs(stage, capacity=True)
        assert all(m is None or m[0] == 'network' for m in modes.values())


@pytest.mark.parametrize('r', [8, 12])
def test_subspace_chart(r):
    torch.manual_seed(121)
    eye = torch.eye(r)
    x = torch.randn(6, 3*r, r)
    x = (x*torch.tensor([0., .001, .1, 1., 30., 99.])[:, None, None]).requires_grad_()
    u = bounded_frame(x, eye)
    torch.testing.assert_close(u.mT @ u, eye.expand(6, r, r), atol=1e-6, rtol=2e-6)
    assert torch.linalg.svdvals(u[:, :r]).min() >= .5-2.e-6
    other = -u.flip(-1)
    assert mismatch(u, other).max() < 1.e-10
    info = direction_summary([u.detach(), other.detach(), u.detach()])
    assert info['direction_overlap'] == pytest.approx(1., abs=1.e-6)
    assert info['cross_group'] == pytest.approx(
        torch.stack([(a.mT @ b).square().sum()/r for i, a in enumerate(u.detach())
                     for j, b in enumerate(u.detach()) if i != j]).mean().item(), abs=1.e-6)
    u.sum().backward()
    assert x.grad.isfinite().all() and x.grad[0].norm() > 0


def model_and_data(stage, device='cpu'):
    torch.manual_seed(721)
    m = network(1) if stage == 1 else EfficientDirection(stage)
    with torch.no_grad():
        m.local[-1].weight.normal_(std=.16)
        if stage > 1:
            m.rotation.normal_(std=.05)
    live = torch.arange(256)[None] < torch.tensor([1, 12, 73, 256])[:, None]
    code = torch.randn(4, 256, stage*16)*live[..., None]
    state = dict(code=code, live=live, scale=.01,
                 factors=torch.randn(4, 256, 64, m.width).half()*live[..., None, None])
    if stage == 1:
        state['prefix'] = torch.zeros(4, 16, 64)
    else:
        state['wire_mean'] = torch.randn(4, 16, m.prefix_width)*(live.view(4, 16, 16).any(-1, keepdim=True))
    return m.to(device), state


@pytest.mark.parametrize('stage', [1, 2, 3])
def test_batch_gradients_and_analytical_cost(stage):
    m, data = model_and_data(stage)
    common = m.basis[:, :m.rank]
    samples = EfficiencySamples(data, 4, 'cpu', common)
    rng = torch.Generator().manual_seed(7)
    x, live, cue, rows, grams = samples.draw(rng)
    eps = torch.randn_like(x)*math.sqrt(.05)
    residual, (tx, ratio, scale), penalty, stats = paired_errors(m, x, live, cue, eps, .05, rng)
    assert (penalty is not None) == (stage > 1)
    expected, benefit, cost = expected_loss(grams, tx, ratio, scale)
    mean_terms = grams[1]
    torch.testing.assert_close(expected, mean_terms[:, 0].mean()-benefit+cost)
    a, _, _ = energy_parts(x, live, common)
    assert (a > 0).all()
    g = samples.factors[rows].float()*samples.scale
    torch.testing.assert_close(grams, summary_grams(g, live, common))
    mean_g = g.reshape(4, 16, 16, 64, -1).sum(2)
    n = live.reshape(4, 16, 16).sum(2).clamp_min(1)
    masses = torch.stack((mean_g.square().sum((-1, -2)),
                          (mean_g @ common).square().sum((-1, -2))), -1)/n[..., None]
    terms = cost_terms(grams[0], masses, energy_parts(x, live, common), ratio)
    alpha, beta = evaluate_terms(terms, tx)
    torch.testing.assert_close(expected, (alpha*beta).mean())
    values, deriv = samples.response(rows, residual, .05, chunk=3)
    reference = (g @ residual).view(4, 16, 16, 64, 2).sum(2).square().sum((0, 1, 2))/(4*.05)
    torch.testing.assert_close(values, reference)
    torch.testing.assert_close(deriv, torch.autograd.grad(reference.sum(), residual)[0])
    actual = step_gradients(m, samples, rng, rng)
    assert actual.shape == (len(METRICS),) and torch.isfinite(actual).all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    if stage > 1:
        assert actual[METRICS.index('relative_grad')] == pytest.approx(CONSISTENCY, abs=1.e-6)


def test_clean_uses_same_receiver_scale_and_axes():
    m, data = model_and_data(2)
    x, live, cue = (data[k] for k in ('code', 'live', 'wire_mean'))
    _, mu, count = grouped(x, live)
    common = m.basis[:, :m.rank]
    tx = m.axes(m.shared(), m.choose(cue, mu, count, None))
    ratio = torch.full_like(count, FIXED)
    sent, scale = known_map(x, live, common, tx, ratio)
    torch.testing.assert_close(apply_decision(sent, live, common, tx, ratio, scale), x)
    torch.testing.assert_close(apply_decision(sent, live, common, tx, ratio, 1.2*scale), 1.2*x)
    noisy = sent+.2*torch.randn_like(sent)
    rx = m.axes(m.shared(), m.choose(cue, grouped(noisy, live)[1], count, .04))
    recovered, estimate = known_map(noisy, live, common, rx, ratio, .04)
    torch.testing.assert_close(apply_decision(noisy, live, common, rx, ratio, estimate), recovered)
    residual, _, _, _ = paired_errors(m, x, live, cue, torch.zeros_like(sent), 0., torch.Generator())
    assert residual.abs().max() < 6.e-6


def test_full_chain_and_snapshot(tmp_path):
    models, hashes, prefix = [], ['a', 'b', 'c'], []
    for stage in (1, 2, 3):
        m, _ = model_and_data(stage)
        models.append(m)
        plan = start_plan(stage, hashes[:stage], prefix[:], {}, 45000, 384, 42, .0008,
                          coordinated=stage > 1, partial=stage > 1, efficiency=True)
        path = tmp_path/f'q{stage}'/'train'/'final.pt'
        path.parent.mkdir(parents=True)
        torch.save(dict(plan=plan, model=m.state_dict(), step=45000), path)
        prefix.append(digest(path))
    bank, ids = frozen_prefix(tmp_path, hashes, 3, 'cpu', coordinated=True, partial=True)
    assert ids == prefix
    counts = [2, 17, 256, 1, 13]
    q = torch.randint(1, 4, (sum(counts),))
    q[:2] = 1
    q[-14] = 3
    x = torch.randn(len(q), 96)*(torch.arange(96) < torch.tensor(ENDS)[q, None])
    y = transform(x, q, counts, models, None, 2)
    torch.testing.assert_close(transform(y, q, counts, bank, 0., 4), x, rtol=2.e-5, atol=6.e-6)
    for k in (1, 2, 3):
        seg = Segment.from_packet(q, counts, k)
        a, b = [dense_segment(v, seg, k)[0] for v in (x, y)]
        torch.testing.assert_close(a.square().sum((1, 2)), b.square().sum((1, 2)), rtol=3e-6, atol=1e-6)
        lower = transform(x[:, :ENDS[k]], q.clamp_max(k), counts, bank[:k], None, 2)
        torch.testing.assert_close(y[:, :ENDS[k]], lower)
