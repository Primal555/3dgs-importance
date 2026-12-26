import pytest
import torch

from gaussian_jscc.block_direction import BlockStretch, Segment
from gaussian_jscc.independent_direction import (
    FREE, SharedDirection, average_projector, block_map, common_basis, link_loss, pad_blocks)
from gaussian_jscc.independent_direction_replay import choose, diagnose, receive_prefix, signals


def example():
    torch.manual_seed(110)
    n = 282
    counts = [256, 1, 25]
    target = torch.linalg.qr(torch.randn(n, 16, 4)).Q
    valid = torch.arange(n) % 4 != 2
    basis = common_basis([average_projector(target, valid)])
    net = SharedDirection(basis)
    with torch.no_grad():
        net.point[-1].weight.mul_(42)
        net.local[-1].weight.mul_(42)
    code, live = pad_blocks(torch.randn(n, 16)*.7, counts)
    return net, code, live, pad_blocks(target, counts)[0], pad_blocks(valid, counts)[0]


def test_shared_inference_without_sender_state_and_without_noise():
    tx, x, live, _, _ = example()
    u = tx(x, live, 0.)
    torch.testing.assert_close(u.transpose(-1, -2) @ u, torch.eye(4).expand(3, 256, 4, 4),
                               atol=2.e-6, rtol=2.e-6)
    assert (tx.basis[:, FREE:].T @ u).abs().max() < 1.e-6
    y = block_map(x, u, live)
    rx = SharedDirection(torch.eye(16))
    rx.load_state_dict(tx.state_dict())
    v = rx(y, live, 0.)
    torch.testing.assert_close(v, u, atol=2.e-6, rtol=2.e-6)
    torch.testing.assert_close(block_map(y, v, live, 0.), x, atol=3.e-6, rtol=2.e-6)
    torch.testing.assert_close(x.square().sum((1, 2)), y.square().sum((1, 2)))
    assert not y[~live].any()


def test_training_waveform_matches_ragged_block_stretch():
    model, x, live, _, _ = example()
    u = model(x, live, 0.)
    seg = Segment.from_packet(torch.ones(int(live.sum()), dtype=torch.long), live.sum(1), 1)
    sent = block_map(x, u, live)
    base, _ = BlockStretch(seg, u[live]).send(x[live])
    torch.testing.assert_close(sent[live], base, atol=1.e-6, rtol=2.e-6)
    noisy = sent+torch.randn_like(sent)*.22
    v = model(noisy, live, .22**2)
    found = block_map(noisy, v, live, .22**2)
    expected, _ = BlockStretch(seg, v[live]).receive(noisy[live], .22**2)
    torch.testing.assert_close(found[live], expected, atol=1.e-6, rtol=2.e-6)
    noisy[~live] = 100
    noisy[0] *= 7
    torch.testing.assert_close(model(noisy, live, .22**2)[1:], v[1:])
    with pytest.raises(ValueError):
        pad_blocks(x[live], [256, 26, 0])


def test_noisy_loss_reaches_both_local_and_point_heads():
    model, x, live, target, visible = example()
    loss, stats = link_loss(model, x, live, target, visible, torch.randn_like(x)*.22, .22**2)
    loss.backward()
    assert torch.isfinite(stats).all() and (stats[1:] <= 1.00001).all()
    for head in (model.local, model.point, model.stem):
        assert all(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0 for p in head.parameters())


def test_full_gram_preserves_old_projector_and_trains_on_remaining_directions():
    model, x, live, target, visible = example()
    eps = torch.randn_like(x)*.22
    before, _ = link_loss(model, x, live, target, visible, eps, .22**2)
    gram = target @ target.transpose(-1, -2)
    gram = gram*visible[..., None, None]*(len(x)/(4*visible.sum()))
    same, stats = link_loss(model, x, live, target, visible, eps, .22**2, gram=gram)
    torch.testing.assert_close(same, before)
    torch.testing.assert_close(stats[5], before)
    torch.testing.assert_close(stats[6], torch.tensor(1.))
    for grad in (before, same):
        assert torch.isfinite(grad)
    # 只监督与旧四方向正交的十二维，训练梯度仍需经过两端。
    complement = (torch.eye(16)-target @ target.transpose(-1, -2))*live[..., None, None]
    loss, _ = link_loss(model, x, live, target, visible, eps, .22**2, gram=complement)
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    for head in (model.local, model.point):
        assert head[-1].weight.grad.norm() > 0


def test_replay_receiver_needs_one_observation_and_no_teacher():
    model, x, live, target, visible = example()
    z = x[live]
    q = torch.tensor([1, 2, 3]).repeat(len(z)//3)
    seg = Segment.from_packet(q, live.sum(1), 1)
    eps = torch.randn(4, *z.shape)*.22
    clean, noisy, audit, frame, sent = signals(model, z, eps, .22**2, seg, 2)
    assert audit['peak_group_energy_error'] < 2.e-6
    torch.testing.assert_close(clean['independent'][0], z, atol=3.e-6, rtol=2.e-6)
    torch.testing.assert_close(choose(model, z, seg.counts, 0., 1), frame)
    for i, noise in enumerate(eps):
        decoded, _, _ = receive_prefix(model, sent+noise, seg, .22**2, 1)
        torch.testing.assert_close(decoded, noisy['independent'][i])
        known, _ = BlockStretch(seg, frame).receive(sent+noise, .22**2)
        torch.testing.assert_close(known, noisy['matched'][i])
    diag = diagnose(model, target[live], visible[live], frame, sent, z, eps, noisy)
    assert diag['sensitive_error']['natural'] == pytest.approx(1., abs=1.e-6)
    assert 0 < diag['tx_teacher'] <= diag['available_teacher'] < 1
