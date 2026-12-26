import pytest
import torch

from gaussian_jscc.block_direction import RATIO, Segment
from gaussian_jscc.independent_direction import pad_blocks
from gaussian_jscc.independent_direction_replay import (
    previous_model, receive_prefix, report_models, signals)
from gaussian_jscc.mean_direction_model import VERSION as FIXED, MeanDirection, grouped
from gaussian_jscc.mean_power import (
    VERSION, MeanPowerDirection, gain_map, power_link_loss, training_ratio)


def example(counts=(256, 1, 21, 33), variable=True):
    torch.manual_seed(548)
    n = sum(counts)
    basis = torch.linalg.qr(torch.randn(16, 16)).Q
    net = MeanPowerDirection(basis)
    with torch.no_grad():
        net.local[-1].weight.mul_(42)
        if variable:
            net.gain.weight.normal_(0., .45)
    x, mask = pad_blocks(torch.randn(n, 16), counts)
    eps = torch.randn_like(x)*.22
    seg = Segment.from_packet(torch.arange(n) % 3+1, counts, 1)
    return net, x, mask, eps, seg


def test_initialization_reproduces_fixed_direction_network():
    model, x, live, eps, _ = example(variable=False)
    fixed = MeanDirection(model.basis)
    fixed.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith('gain.')})
    sent, u, a, _ = model.transfer(x, live)
    expected, v = fixed.transform(x, live)
    torch.testing.assert_close(u, v)
    torch.testing.assert_close(a, torch.full_like(a, RATIO))
    torch.testing.assert_close(sent, expected, rtol=2.e-6, atol=2.e-6)
    for var in (0., .22**2):
        actual = model.transfer(sent+eps, live, var)[0]
        ref = fixed.transform(sent+eps, live, var)[0]
        torch.testing.assert_close(actual, ref, rtol=3.e-6, atol=3.e-6)


def test_group_ratios_and_independent_inversion_with_partial_blocks():
    model, x, live, eps, seg = example()
    sent, tx, ratios, scale = model.transfer(x, live)
    assert ratios[0].std() > .001
    torch.testing.assert_close(sent.square().sum((1, 2)), x.square().sum((1, 2)))
    assert not sent[~live].any()
    receiver = MeanPowerDirection(model.basis)
    receiver.load_state_dict(model.state_dict())
    clean, rx, estimate, inferred = receiver.transfer(sent, live, 0.)
    torch.testing.assert_close(clean, x, rtol=3.e-6, atol=3.e-6)
    for actual, expected in ((rx, tx), (estimate, ratios), (inferred, scale)):
        torch.testing.assert_close(actual, expected, rtol=2.e-6, atol=2.e-6)
    obs = sent+eps
    got = receive_prefix(receiver, obs[live], seg, .22**2, 1)[0]
    obs[~live] = 100
    restored = receiver.transfer(obs, live, .22**2)[0]
    torch.testing.assert_close(restored[live], got)
    assert not restored[~live].any()
    assert not receiver.transfer(torch.zeros_like(obs), live, .05)[0].any()


def test_nonuniform_estimator_matches_dense_block_inverse_trace():
    model, code, live, _, _ = example((19,))
    model = model.double()
    x, mu, n = grouped(code.double(), live)
    frame, gain = model.decide(mu, n, .03)
    gain = gain.detach()
    gain[:, 0], gain[:, 1] = 1.17, 1.89
    common = model.basis[:, :4]
    dense = []
    for i, size in enumerate((16, 3)):
        u = frame[0, i]
        mean = torch.full((size, size), 1./size, dtype=x.dtype)
        eye = torch.eye(16, dtype=x.dtype)
        dense.append(torch.kron(mean, eye+(RATIO-1)*(common @ common.T))+
                     torch.kron(torch.eye(size)-mean, eye+(gain[0, i]-1)*(u @ u.T)))
    block = torch.block_diag(*dense)
    inverse = torch.linalg.inv(block)
    y = code[live].double().flatten()
    z = inverse @ y
    scale = ((y.square().sum()-.03*len(y))/(z.square().sum()-.03*inverse.square().sum())).sqrt()
    result, actual = gain_map(x, mu, n, live, common, frame, gain, .03)
    torch.testing.assert_close(actual[0], scale, rtol=2.e-7, atol=1.e-7)
    torch.testing.assert_close(result[live].flatten(), z*scale, rtol=2.e-6, atol=1.e-6)


def test_same_waveform_controls_and_gradients():
    net, x, live, eps, seg = example()
    target = torch.linalg.qr(torch.randn(*x.shape, 4)).Q
    gram = target @ target.transpose(-1, -2)*live[..., None, None]
    logits = []
    def hook(module, inputs, out):
        out.retain_grad()
        logits.append(out)
    handle = net.gain.register_forward_hook(hook)
    loss, stats = power_link_loss(net, x, live, target, live, eps, .22**2, gram=gram)
    handle.remove()
    loss.backward()
    assert len(logits) == 2 and all(u.grad.norm() > 0 for u in logits)
    assert all(p.grad.norm() > 0 and torch.isfinite(p.grad).all() for p in net.parameters())
    assert len(stats) == 12 and torch.isfinite(stats).all()
    z, noise = x[live], eps[live][None]
    ratio = training_ratio(net, {'a': (x, live)}, 2)
    assert ratio == pytest.approx(stats[8].item(), rel=2.e-6)
    clean, noisy, audit, _, sent = signals(net, z, noise, .22**2, seg, 2, ratio)
    torch.testing.assert_close(noisy['independent'][0], receive_prefix(net, sent+noise[0], seg, .22**2, 1)[0])
    residual = noisy['independent'][0]-z
    expected = ((residual.unsqueeze(-1)*target[live]).sum(-2)**2).sum()
    torch.testing.assert_close(loss, expected/(len(x)*.22**2))
    assert audit['group_energy_moved_pct'] > 0 and audit['rx_ratio_mae'] > 0
    assert set(noisy) == set(clean) | {'matched', 'matched_gain'}
    for control in ('fixed_ratio', 'uniform_ratio', 'independent'):
        torch.testing.assert_close(clean[control][0], z, rtol=2.e-6, atol=3.e-6)
    assert not torch.equal(noisy['independent'], noisy['matched_gain'])
    other = signals(net, z, noise, .22**2, seg, 2, 1.75)[1]
    for key in ('natural', 'fixed_ratio', 'independent', 'matched', 'matched_gain'):
        torch.testing.assert_close(noisy[key], other[key])
    assert not torch.equal(noisy['uniform_ratio'], other['uniform_ratio'])


def test_checkpoints_preserve_pairing(tmp_path):
    net, *_ = example()
    plan = dict(version=VERSION, condition=16, seed=42, per_point_gram=True, grams={'truck': 'a'},
                gain='adaptive', calibration='train')
    final = dict(step=4, plan=plan, model=net.state_dict())
    old = dict(plan, version=FIXED)
    del old['gain'], old['calibration']
    path = tmp_path/'old.pt'
    torch.save(dict(final, plan=old, model=MeanDirection(net.basis).state_dict()), path)
    assert type(previous_model(path, final)) is MeanDirection
    with pytest.raises(ValueError):
        previous_model(path, dict(final, plan=dict(plan, seed=7)))
    torch.save(dict(final, step=2), tmp_path/'step_000002.pt')
    reports, _ = report_models(tmp_path, final, [2])
    assert isinstance(reports['step_000002'], MeanPowerDirection)
