from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.anchored_direction import AnchoredDirection, prefix_moments, projection_cost
from gaussian_jscc.anchored_render import Replay, RENDER_METRICS, paired_loss
from gaussian_jscc.block_direction import Segment
from gaussian_jscc.coordinated_direction import axis_misalignment, similarity
from gaussian_jscc.coordinated_objective import PackedSamples, step_gradients, ANCHORED_METRICS
from gaussian_jscc.mean_direction_model import grouped
from gaussian_jscc.progressive_power import ENDS, dense_segment, network, prefix_cue, transform
from gaussian_jscc.progressive_power_cache import replay_fields
from gaussian_jscc.progressive_power_eval import variants


def test_packet_replay_keeps_actual_receiver_and_transmitted_prefix(tmp_path):
    raw = SimpleNamespace(counts=[2, 1], tiers=torch.tensor([1, 2, 2]), received=torch.randn(3, 48))
    tx = SimpleNamespace(clean=raw)
    rx = SimpleNamespace(unit=torch.randn(3, 3), gains=torch.randn(2, 2),
                         frame=torch.randn(6), power=.1)
    sent = raw.received.clone()
    sent[:, :16] *= 2
    fields = replay_fields(tx, rx, sent)
    torch.save(fields, tmp_path/'packet.pt')
    saved = torch.load(tmp_path/'packet.pt', weights_only=True)
    assert torch.equal(saved['sent'], sent)
    assert torch.equal(saved['unit'], rx.unit)
    assert torch.equal(saved['gains'], rx.gains)
    assert saved['counts'].tolist() == [2, 1]
    with pytest.raises(ValueError):
        replay_fields(tx, rx, sent[:2])


def test_prefix_statistics_with_short_groups_and_noise_debias():
    x = torch.full((1, 256, 16), 40.)
    x[:, :2] = torch.tensor([1., 3.])[None, :, None]
    x[:, 16] = -1.
    n = torch.zeros(1, 16, 1)
    n[:, :2, 0] = torch.tensor([2., 1.])
    m, v = prefix_moments(x, n, .1)
    assert (m[:, 0] == 2).all() and (m[:, 1] == -1).all()
    assert not m[:, 2:].any() and not v[:, 1:].any()
    torch.testing.assert_close(v[:, 0], torch.full_like(v[:, 0], .95))


@pytest.mark.parametrize('angle', [1.e-7, 1.e-4, .45])
def test_stable_axis_loss_and_derivative(angle):
    a = torch.tensor(angle, dtype=torch.float32, requires_grad=True)
    u = torch.tensor([[1., 0., 0., 0.]])
    v = torch.stack((a.cos(), a.sin(), a*0, a*0))[None]
    loss = axis_misalignment(u, v)
    assert torch.equal(loss, axis_misalignment(-u, v))
    grad, = torch.autograd.grad(loss, a)
    gold = torch.tensor(angle, dtype=torch.float64, requires_grad=True)
    w = torch.stack((gold.cos(), gold.sin(), gold*0, gold*0))[None]
    ref = 1.-similarity(u.double(), w)
    assert float(loss.detach()) == pytest.approx(float(gold.detach().sin().square()), rel=1.e-6, abs=1.e-21)
    assert float(grad) == pytest.approx(float(torch.autograd.grad(ref, gold)[0]), rel=2.e-6, abs=1.e-13)


def make_case(stage):
    torch.manual_seed(321)
    bank = [network(1)]
    for level in range(2, stage+1):
        basis = torch.linalg.qr(torch.randn(16*level, 16*level)).Q
        model = AnchoredDirection(level, basis)
        with torch.no_grad():
            model.local[-1].weight.normal_(std=.2)
        bank.append(model)
    counts = [2, 17, 256, 5]
    labels = torch.randint(1, stage+1, (sum(counts),))
    labels[:2] = 1
    labels[2:19] = stage
    labels[-1] = stage
    x = torch.randn(len(labels), ENDS[stage])*(torch.arange(ENDS[stage]) < torch.tensor(ENDS)[labels, None])
    return bank, x, labels, counts


@pytest.mark.parametrize('k', [2, 3])
def test_anchored_mixed_inverse_and_power(k):
    bank, x, q, counts = make_case(k)
    y = transform(x, q, counts, bank, None, 2)
    recovered = transform(y, q, counts, bank, 0., 1)
    torch.testing.assert_close(recovered, x, rtol=2.e-5, atol=8.e-6)
    assert not y[torch.arange(ENDS[k]) >= torch.tensor(ENDS)[q, None]].any()
    for tier in range(1, k+1):
        s = Segment.from_packet(q, counts, tier)
        a = dense_segment(x, s, tier)[0]
        b = dense_segment(y, s, tier)[0]
        torch.testing.assert_close(a.square().sum((1, 2)), b.square().sum((1, 2)), rtol=4.e-6, atol=1.e-5)
        other = transform(x[:, :ENDS[tier]], q.clamp_max(tier), counts, bank[:tier], None, 1)
        torch.testing.assert_close(y[:, :ENDS[tier]], other)
    assert [a[0] for a in variants(bank, bank[-1])][-3:] == ['public', 'before_render', 'protected']
    seg = Segment.from_packet(q, counts, k)
    a, valid = dense_segment(x, seg, k)
    prior = prefix_cue(y, seg, k, valid, full=True)
    _, mu, n = grouped(a, valid)
    same = grouped(prior, valid)[1].repeat_interleave(16, 1)
    assert not torch.allclose(bank[-1].choose(prior, mu, n, None), bank[-1].choose(same, mu, n, None))


@pytest.mark.parametrize('k', [2, 3])
def test_anchored_gradients_only_change_local(k):
    bank, x, q, counts = make_case(k)
    model = bank[-1]
    sent = transform(x, q, counts, bank[:-1], None, 4)
    seg = Segment.from_packet(q, counts, k)
    code, live = dense_segment(x, seg, k)
    prefix = prefix_cue(sent, seg, k, live, full=True)
    state = dict(code=code, live=live, wire_mean=grouped(prefix, live)[1], wire=prefix,
                 factors=torch.randn(*live.shape, 64, code.size(-1)).half(), scale=.003)
    src = PackedSamples(state, len(code), 'cpu')
    rng = torch.Generator().manual_seed(7)
    basis = model.basis.clone()
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        values = step_gradients(model, src, rng, rng)
        item = dict(zip(ANCHORED_METRICS, values.tolist(), strict=True))
        assert item['relative_grad'] == pytest.approx(.2, abs=1.e-6)
        assert item['shared_grad'] == 0 and item['scale_squared'] > 1
        assert torch.isfinite(values).all() and item['local_main_grad'] > 0
        opt.step()
    assert torch.equal(basis, model.basis)
    assert all(n.startswith('local.') for n, _ in model.named_parameters())
    diag = projection_cost(model, src, 456)
    assert diag['public_ratio']-diag['local_ratio'] == pytest.approx(
        diag['direction_saved']+diag['normalization_saved'], abs=1.e-6)


def test_paired_loss_changes_gradient_with_reference():
    current = torch.tensor([.02, .02], requires_grad=True)
    base = torch.tensor([.01, .04], requires_grad=True)
    loss = paired_loss(current, base)
    loss.sum().backward()
    assert loss[0] > 0 > loss[1] and current.grad[0] > current.grad[1] > 0
    assert base.grad is None


def test_anchored_schedule_and_checkpoint_identity(tmp_path):
    from collections import Counter
    from gaussian_jscc.progressive_power_training import start_plan, schedule
    from gaussian_jscc.progressive_power_cache import frozen_prefix
    from gaussian_jscc.progressive_power import VERSION, TRAIN
    from gaussian_jscc.online_geometry_training import digest

    q1 = tmp_path/'q1/train/final.pt'
    q1.parent.mkdir(parents=True)
    torch.save(dict(plan=dict(version=VERSION, stage=1, base=['a'], prefix=[], steps=45000),
                    step=45000, model=network(1).state_dict()), q1)
    plan = start_plan(2, ['a', 'b'], [digest(q1)], {}, 45000, 384, 42, .0008,
                      coordinated=True, partial=True, anchored=True)
    counts = Counter(schedule(i) for i in range(plan['render_steps']))
    assert plan['steps'] == 45150
    assert all(counts[n, 'uniform'] == 40 and counts[n, 'mixed'] == 10 for n in TRAIN)
    q2 = tmp_path/'q2/train/final.pt'
    q2.parent.mkdir(parents=True)
    for step in (45000, 45150):
        torch.save(dict(plan=plan, step=step, model=AnchoredDirection(2).state_dict()), q2)
        if step == 45000:
            with pytest.raises(ValueError):
                frozen_prefix(tmp_path, plan['base'], 2, 'cpu', coordinated=True, anchored=True)
        else:
            bank, _ = frozen_prefix(tmp_path, plan['base'], 2, 'cpu', coordinated=True, anchored=True)
            assert isinstance(bank[-1], AnchoredDirection)
            with pytest.raises(ValueError):
                frozen_prefix(tmp_path, plan['base'], 2, 'cpu', coordinated=True, anchored=False)


@pytest.mark.parametrize('stage', [2, 3])
def test_render_replay_matches_independent_wire(monkeypatch, stage):
    from gaussian_jscc import anchored_render as ar
    bank, raw, q, counts = make_case(stage)
    tx = transform(raw, q, counts, bank[:-1], None, 2)
    seg = Segment.from_packet(q, counts, stage)
    code, live = dense_segment(tx, seg, stage)
    rec = dict(sent=tx, counts=torch.tensor(counts), tiers=q, gains=torch.ones(4, stage),
               frame=torch.tensor([0., 0., 0., 1., 1., 1.]), unit=torch.rand(len(q), 3), power=torch.tensor(.1))
    batch = Replay(dict(replay=rec, code=code, live=live, plan=dict(fields=dict(attributes=12))), stage, 'cpu')
    model = bank[-1]
    public = AnchoredDirection(stage, model.basis, public=True)
    noise = torch.randn_like(tx)*.2
    noise.masked_fill_(torch.arange(len(tx[0])) >= torch.tensor(ENDS)[q, None], 0.)
    reader = SimpleNamespace(transmit=lambda z, snr, generator: noise.clone(),
                             symbol_mask=lambda t, w: torch.arange(w) < torch.tensor(ENDS)[t, None],
                             set_scene_geometry=lambda geom: None)
    expected = []
    for net in [bank[:-1]+[public], bank]:
        wave = transform(raw, q, counts, net, None, 2)
        expected.append(transform(wave+noise, q, counts, net, .05, 2))
    observed = []

    def decode(attr, packet, rx, size):
        observed.append(packet.received.clone())
        return packet.received

    def fake_pullback(attr, sample, gains, q, xyz, live, rx, geom, pixel):
        return pixel.transpose(0, 1)

    batch.grad.size = 1
    monkeypatch.setattr(ar, 'decoded_scene', decode)
    monkeypatch.setattr(ar, 'render', lambda x, *args: x)
    monkeypatch.setattr(ar, 'pullback', fake_pullback)
    scene = SimpleNamespace(record=dict(white_background=False), degree=3)
    target = SimpleNamespace(get=lambda cam, device: raw)
    values = batch.update(model, public, bank[:-1], reader, scene, [0, 1], target, 304)
    for a, b in zip(observed, expected, strict=True):
        torch.testing.assert_close(a, b, atol=1.e-5, rtol=2.e-5)
    info = dict(zip(RENDER_METRICS, values.tolist(), strict=True))
    assert info['relative_grad'] == pytest.approx(.2, abs=1.e-6)
    assert info['local_main_grad'] > 0 and torch.isfinite(values).all()
    assert all(p.grad is None for layer in bank[:-1] for p in layer.parameters())
