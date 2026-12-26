import pytest
import torch

from gaussian_jscc.direction_gram import factor_plan, training_factors
from gaussian_jscc.independent_direction import pad_blocks
from gaussian_jscc.independent_direction_replay import previous_model
from gaussian_jscc.mean_power import VERSION, MeanPowerDirection, group_response_loss, power_link_loss


def test_packed_responses_keep_normalized_point_blocks_and_signs(tmp_path):
    torch.manual_seed(72)
    hashes = {'layer_01.pt': 'base', 'truck/directions.pt': 'labels', 'truck/plan.json': 'scene'}
    spec = dict(pilot_views=['train'], views=['val'], pilot_draws=list(range(8)),
                attribute_draws=[98], fit_probes_per_draw=8, selection_seed=42, geometry_draw=17)
    plan = factor_plan('truck', hashes, spec)
    path = tmp_path/'factors.pt'
    raw = torch.randn(19, 64, 16)
    raw[0].zero_()
    raw[1] *= 1.e-20
    gram = raw.double().transpose(1, 2).bmm(raw.double())
    gram /= gram.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None].clamp_min(1.e-80)*9
    gram = gram.float()
    torch.save(dict(plan=plan, factors=raw), path)
    _, mask = pad_blocks(torch.zeros(19), [1, 18])
    j = training_factors(path, 'truck', hashes, spec, gram, mask)
    assert not j[~mask].any() and not j[0].any()
    assert torch.equal(j[mask].sign(), raw.sign())
    torch.testing.assert_close(j[mask].transpose(1, 2).bmm(j[mask]), gram, atol=1e-8, rtol=2e-6)
    with pytest.raises(ValueError):
        training_factors(path, 'truck', hashes, dict(spec, selection_seed=98), gram, mask)
    torch.save(dict(plan=plan, factors=raw.flip(0)), path)
    with pytest.raises(ValueError):
        training_factors(path, 'truck', hashes, spec, gram, mask)


def test_subnormal_gram_checks_storage_precision_but_retains_signed_response(tmp_path):
    hashes = {'layer_01.pt': 'base', 'truck/directions.pt': 'labels', 'truck/plan.json': 'scene'}
    spec = dict(pilot_views=['train'], views=['val'], pilot_draws=list(range(8)),
                attribute_draws=[98], fit_probes_per_draw=8, selection_seed=42, geometry_draw=17)
    path = tmp_path/'factors.pt'
    raw = torch.zeros(2, 64, 16)
    raw[0, :, 0] = 4.e-23
    raw[0, :, 1] = -1.e-23
    raw[1] = 1.e-26
    torch.save(dict(plan=factor_plan('truck', hashes, spec), factors=raw), path)
    gram = torch.zeros(2, 16, 16)
    for part in raw.split(8, dim=1):
        gram.baddbmm_(part.transpose(1, 2), part)
    gram /= 64
    gram[0] = gram[0].double()/gram[0].double().trace()
    _, live = pad_blocks(torch.zeros(2), [2])
    out = training_factors(path, 'truck', hashes, spec, gram, live)
    expected = raw[0].double()/raw[0].double().norm()
    torch.testing.assert_close(out[0, 0], expected.float())
    assert not out[0, 1:].any()
    assert (out[0, 0, :, 1] < 0.).all()


def test_same_sign_adds_and_opposite_cancels_only_within_group():
    eps = torch.zeros(2, 32, 16)
    eps[0, 0, 0] = eps[0, 1, 0] = 1.
    eps[0, 16, 0] = eps[1, 0, 0] = -1.
    j = torch.zeros(2, 32, 2, 16)
    j[:, :, 0, 0] = 1.
    value, stats = group_response_loss(eps, j, .5)
    assert float(value) == 6 and stats.tolist() == [6., 2.]
    j[0, 1].neg_()
    value, stats = group_response_loss(eps, j, .5)
    assert float(value) == 2 and stats.tolist() == [2., -2.]


def test_joint_gradient_matches_explicit_group_gram():
    torch.manual_seed(81)
    e = torch.randn(2, 32, 16, requires_grad=True, dtype=torch.float64)
    j = torch.randn(2, 32, 64, 16, dtype=torch.float64)
    loss, stats = group_response_loss(e, j, .05)
    a = j.reshape(2, 2, 16, 64, 16).transpose(2, 3).reshape(-1, 64, 256)
    x = e.reshape(-1, 256, 1)
    oracle = (x.transpose(1, 2) @ (a.transpose(1, 2) @ a) @ x).sum()/.1
    point = (j @ e[..., None]).square().sum()/.1
    torch.testing.assert_close(loss, oracle)
    torch.testing.assert_close(stats[1], oracle-point)
    torch.testing.assert_close(torch.autograd.grad(loss, e)[0], torch.autograd.grad(oracle, e)[0])


def test_group_objective_backpropagates_through_both_endpoints():
    torch.manual_seed(74)
    net = MeanPowerDirection(torch.eye(16))
    x, live = pad_blocks(torch.randn(299, 16), [256, 43])
    j = torch.randn(2, 256, 64, 16)*live[..., None, None]/512.
    gram = j.transpose(-2, -1) @ j
    target = torch.linalg.qr(torch.randn(2, 256, 16, 4)).Q
    eps = torch.randn_like(x)*.21
    outputs = []
    def hook(module, inputs, out):
        out.retain_grad()
        outputs.append(out)
    handles = [m.register_forward_hook(hook) for m in (net.gain, net.local)]
    loss, stats = power_link_loss(net, x, live, target, live, eps, .21**2, gram=gram, factors=j)
    for h in handles:
        h.remove()
    loss.backward()
    assert len(outputs) == 4 and all(torch.isfinite(y.grad).all() and y.grad.norm() > 0 for y in outputs)
    assert len(stats) == 14 and torch.isfinite(stats).all() and not stats.requires_grad
    torch.testing.assert_close(stats[-2], loss.detach())
    torch.testing.assert_close(stats[-2]-stats[-1], stats[0])
    # 逐点矩阵只用于记录，替换它不改变同一组响应下的损失。
    other, _ = power_link_loss(net, x, live, target, live, eps, .21**2, gram=gram*2, factors=j)
    torch.testing.assert_close(other, loss, rtol=0., atol=0.)


def test_paired_dynamic_checkpoint_matches_only_point_supervision(tmp_path):
    net = MeanPowerDirection(torch.eye(16))
    old = dict(version=VERSION, grams={'truck': 'a', 'playroom': 'b'}, per_point_gram=True,
               seed=42, loss='point')
    plan = dict(old, group_factors={'truck': 'c', 'playroom': 'd'}, loss='joint')
    now = dict(plan=plan, step=24000, model=net.state_dict())
    path = tmp_path/'old.pt'
    torch.save(dict(now, plan=old), path)
    assert isinstance(previous_model(path, now), MeanPowerDirection)
    for change in (dict(seed=3), dict(grams={}), dict(group_factors={})):
        with pytest.raises(ValueError):
            previous_model(path, dict(now, plan=dict(plan, **change)))
    torch.save(now, path)
    with pytest.raises(ValueError):
        previous_model(path, now)
