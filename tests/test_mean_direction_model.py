from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.block_direction import RATIO, Segment
from gaussian_jscc.direction_gram import validation
from gaussian_jscc.independent_direction import SharedDirection, pad_blocks
from gaussian_jscc.independent_direction_replay import (
    predicted_signals, previous_model, receive_prefix, report_models, signals)
from gaussian_jscc.independent_direction_training import VERSION as PREVIOUS
from gaussian_jscc.mean_direction import MeanResidualStretch
from gaussian_jscc.mean_direction_model import VERSION, MeanDirection, grouped, mean_link_loss


def example(counts=(256, 1, 21, 33)):
    torch.manual_seed(785)
    n = sum(counts)
    net = MeanDirection(torch.linalg.qr(torch.randn(16, 16)).Q)
    with torch.no_grad():
        net.local[-1].weight.mul_(50)
    z = torch.randn(n, 16)
    x, mask = pad_blocks(z, counts)
    eps = torch.randn_like(x)*.22
    seg = Segment.from_packet(torch.arange(n) % 3+1, counts, 1)
    return net, x, mask, eps, seg


def test_mean_only_and_block_scale_invariance():
    net, x, mask, eps, seg = example()
    u = net(x, mask)
    assert u.shape == (4, 16, 16, 4)
    torch.testing.assert_close(u.transpose(-1, -2) @ u, torch.eye(4).expand(4, 16, 4, 4),
                               rtol=2.e-6, atol=2.e-6)
    changed = x.clone()
    changed[~mask] = 100
    changed[:, :256:16][0] += 5
    changed[:, 1:256:16][0] -= 5
    changed *= torch.tensor([.1, 2., 3., 6.])[:, None, None]
    torch.testing.assert_close(net(changed, mask), u)
    changed[0, :16] += 1
    moved = net(changed, mask)
    torch.testing.assert_close(moved[1:], u[1:])
    assert (moved[0]-u[0]).abs().max() > .001


def test_transmit_and_receive_match_independent_ragged_replay():
    net, x, live, eps, seg = example()
    sent, u = net.transform(x, live)
    rows = u.repeat_interleave(16, 1)[live]
    layer = MeanResidualStretch(seg, rows, net.basis[:, :4])
    expected, _ = layer.send(x[live])
    torch.testing.assert_close(sent[live], expected, atol=2.e-6, rtol=2.e-6)
    torch.testing.assert_close(x.square().sum((1, 2)), sent.square().sum((1, 2)))
    assert not sent[~live].any()
    receiver = MeanDirection(torch.eye(16))
    receiver.load_state_dict(net.state_dict())
    clean, clean_frame = receiver.transform(sent, live, 0.)
    torch.testing.assert_close(clean_frame, u, atol=2.e-6, rtol=2.e-6)
    torch.testing.assert_close(clean, x, atol=3.e-6, rtol=2.e-6)
    obs = sent+eps
    actual, v = receiver.transform(obs, live, .22**2)
    decoded, local, _ = receive_prefix(receiver, obs[live], seg, .22**2, 1)
    torch.testing.assert_close(local, v.repeat_interleave(16, 1)[live])
    torch.testing.assert_close(decoded, actual[live], atol=2.e-6, rtol=2.e-6)
    obs[~live] = 1000
    torch.testing.assert_close(receiver.transform(obs, live, .22**2)[0], actual)
    assert not actual[~live].any()
    assert (v-u).abs().max() > .001


def test_mean_noise_correction_counts_each_group_once():
    net, x, live, _, _ = example((17,))
    _, m, n = grouped(x, live)
    cue = (m[0, :2] @ net.basis)
    cue[:, :4] /= RATIO
    energy = 16*cue[0].square().sum()+cue[1].square().sum()
    rms = ((energy-2*.04*(12+4/RATIO**2))/(17*16)).sqrt()
    torch.testing.assert_close(net.evidence(m, n, .04)[0, :2], (cue/rms).asinh())


def test_awgn_objective_backpropagates_through_both_direction_predictions():
    net, x, live, eps, seg = example()
    target = torch.linalg.qr(torch.randn(*x.shape, 4)).Q
    gram = (target @ target.transpose(-1, -2))*live[..., None, None]
    matrices = []
    def retain(module, inputs, out):
        out.retain_grad()
        matrices.append(out)
    handle = net.local.register_forward_hook(retain)
    loss, stats = mean_link_loss(net, x, live, target, live, eps, .22**2, gram=gram)
    handle.remove()
    loss.backward()
    assert len(matrices) == 2 and torch.isfinite(stats).all()
    for mat in matrices:
        assert mat.grad.norm() > 0 and torch.isfinite(mat.grad).all()
    assert all(p.grad.norm() > 0 and torch.isfinite(p.grad).all() for p in net.parameters())
    noise = eps[live][None]
    clean, noisy, audit, _, _ = signals(net, x[live], noise, .22**2, seg, 2)
    residual = noisy['independent'][0]-x[live]
    energy = ((residual.unsqueeze(-1)*target[live]).sum(-2)**2).sum()
    torch.testing.assert_close(loss, energy/(len(x)*.22**2))
    assert set(clean) == {'natural', 'common', 'independent'}
    assert audit['finite_max_abs'] < 3.e-6 and audit['peak_group_energy_error'] < 2.e-6


def test_checkpoint_compatibility_and_effective_projection_coverage(tmp_path):
    model, x, live, eps, seg = example((1, 18))
    plan = dict(version=VERSION, condition=16, seed=42, per_point_gram=True, grams={'truck': 'a'})
    final = dict(step=4, plan=plan, model=model.state_dict())
    prior = dict(final, plan=dict(plan, version=PREVIOUS, condition=4),
                 model=SharedDirection(model.basis).state_dict())
    path = tmp_path/'old.pt'
    torch.save(prior, path)
    older = previous_model(path, final)
    with pytest.raises(ValueError):
        previous_model(path, dict(final, plan=dict(plan, grams={'truck': 'b'})))
    torch.save(dict(final, step=2), tmp_path/'step_000002.pt')
    reports, _ = report_models(tmp_path, final, [2])
    assert isinstance(reports['step_000002'], MeanDirection)
    hashes = {'layer_01.pt': 'a', 'truck/directions.pt': 'b', 'truck/plan.json': 'c'}
    spec = dict(pilot_views=[1], views=[3], pilot_draws=list(range(8)), attribute_draws=[81],
                fit_probes_per_draw=8, validation_probes_per_draw=2, selection_seed=42, geometry_draw=99)
    path = tmp_path/'gram.pt'
    z = x[live]
    gram = torch.zeros(len(z), 16, 16)
    gram[0] = model.basis[:, :4] @ model.basis[:, :4].T
    torch.save(dict(plan=validation('truck', hashes, spec), gram=gram), path)
    args = SimpleNamespace(eval_chunk=1, mixed_checkpoint=None)
    fake = torch.eye(16, 4).expand(len(z), -1, -1)
    active = torch.ones(len(z), dtype=torch.bool)
    _, y, audit = predicted_signals(args, model, z, eps[live][None], .22**2, seg, 'truck', spec,
                                     fake, active, older, reports, (path, hashes))
    assert 'prior' in y and 'matched' in y
    torch.testing.assert_close(y['step_000002'], y['independent'])
    assert audit['validation']['effective_coverage']['independent'] == pytest.approx(1., abs=1.e-6)
    assert audit['validation']['coverage']['independent'] < .999
