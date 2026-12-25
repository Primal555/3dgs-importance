from collections import Counter
from dataclasses import make_dataclass
import json
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import paired_receiver_experiment as experiment
from gaussian_jscc.direction_distillation import exact_replay
from gaussian_jscc.paired_receiver import (
    SIGMA, Context, Protection, ProtectionReceiver, balanced_backward, pair_losses, protect)
from gaussian_jscc.paired_receiver_experiment import (
    BLOCK, NAMES, SCAN_PERCENT, TRAIN_GEOMETRIES, blocks, geometry_draws, measured,
    replay, schedule, summarize, train_step)


def observations(n=19, pct=5):
    rng = torch.Generator().manual_seed(717)
    z = torch.randn(n, 16, generator=rng)
    u = torch.linalg.qr(torch.randn(n, 16, 4, generator=rng)).Q.contiguous()
    eps = torch.randn(4, n, 16, generator=rng)*SIGMA
    wave, moved = protect(z, u, pct, chunk=17)
    return z, u, eps, wave, moved


def context(live):
    b, n = live.shape
    ids = torch.stack([torch.arange(n).roll(k) for k in (1, 2, 3)], -1).expand(b, -1, -1)
    valid = live[:, :, None] & live[:, ids[0]]
    valid[:, 0] = False
    return Context(live, ids.byte(), valid, torch.randn(b, n, 3, 5), torch.zeros(b, 1, 1))


@pytest.mark.parametrize('pct', SCAN_PERCENT)
def test_oracle_and_actual_receiver_are_paired_across_block_boundaries(pct):
    n = BLOCK+17
    z, u, eps, wave, moved = observations(n, pct)
    expected, audit = exact_replay(z, eps, u, u, pct)
    assert moved == pytest.approx(audit['actual_percent'], abs=1.e-5)
    torch.testing.assert_close(wave.sent.square().sum(-1), z.square().sum(-1))
    data = SimpleNamespace(tx=SimpleNamespace(clean=SimpleNamespace(received=z)),
                           rx=SimpleNamespace(power=.1), clean=blocks(z), basis=blocks(u), noise=eps,
                           protected={pct: Protection(*(blocks(t) for t in wave))},
                           validation=context(torch.arange(2*BLOCK).view(2, BLOCK) < n))
    ideal, metric = replay(data, pct, 1)
    torch.testing.assert_close(ideal[0], z)
    torch.testing.assert_close(ideal[1:], expected, rtol=2.e-6, atol=2.e-6)
    assert metric['sensitive_error_ratio'] == pytest.approx(audit['reference_noise_ratio'], rel=1.e-5)
    observed, _ = replay(data, pct, 2, ProtectionReceiver())
    torch.testing.assert_close(observed[0], wave.sent)
    torch.testing.assert_close(observed[1:], wave.sent+eps)


def test_paired_loss_separates_signal_shift_and_noise_transform():
    z, u, eps, wave, _ = observations()
    def losses(fn):
        return torch.stack(pair_losses(fn, None, SIGMA, z, wave, u, eps[0]))
    torch.testing.assert_close(losses(lambda y, *_: y), torch.ones(4))
    torch.testing.assert_close(losses(lambda y, *_: y+(z-wave.sent)), torch.tensor([0., 1., 0., 0.]))
    assert losses(lambda y, *_: wave.undo_noise(y, u)).max() < 1.e-9


def test_single_observation_never_reads_its_pair_other_blocks_or_padding():
    torch.manual_seed(601)
    receiver = ProtectionReceiver()
    with torch.no_grad():
        receiver.readout[-1].weight.normal_(std=.1)
    live = torch.ones(2, 8, dtype=torch.bool)
    live[1, 5:] = False
    ctx = context(live)
    y = torch.randn(3, 2, 8, 16)
    levels = torch.tensor([SIGMA, SIGMA, 0.])
    out = receiver(y, ctx, levels)
    assert out.isfinite().all() and not out[:, 1, 5:].count_nonzero()
    assert not torch.equal(y[2, 0], out[2, 0])
    y[1:] += 100
    y[0, 0] += 100
    y[0, 1, 5:] += 100
    isolated = receiver(y[:1, 1:], ctx.select(slice(1, None)), levels[:1])
    torch.testing.assert_close(isolated[0, 0], out[0, 1])


@pytest.mark.parametrize('ratio', [.01, 1., 100.])
def test_gradient_balance_tracks_current_scale_across_all_parameters(ratio):
    p, q = torch.tensor(1., requires_grad=True), torch.tensor(1., requires_grad=True)
    stats = balanced_backward(ratio*(3*p+4*q), 0*p+2*q, [p, q])
    wa, wb = stats['signal_weight'], stats['noise_weight']
    torch.testing.assert_close(wa*5*ratio, wb*2)
    torch.testing.assert_close(p.grad, 3*wa*ratio)
    torch.testing.assert_close(q.grad, 4*wa*ratio+2*wb)
    assert float(stats['grad_cos']) == pytest.approx(.8)


def test_exact_fit_of_one_objective_still_updates_the_other():
    p = torch.tensor(3., requires_grad=True)
    stats = balanced_backward(0*p, p.square(), [p])
    assert stats['grad_cos'] == 0 and p.grad == 6


def test_training_draw_is_reproducible_without_receiving_validation_data():
    z, u, _, wave, _ = observations(32)
    ctx = context(torch.ones(4, 8, dtype=torch.bool))
    data = SimpleNamespace(clean=z.view(4, 8, 16), basis=u.view(4, 8, 16, 4),
                           protected={5: Protection(*(x.view(4, 8, -1) for x in wave))},
                           training=[(ctx, SIGMA)])
    torch.manual_seed(73)
    model = ProtectionReceiver()
    opt = torch.optim.AdamW(model.parameters())
    gen = torch.Generator().manual_seed(81)
    state = gen.get_state()
    stats = train_step(model, opt, data, 5, 0, 3, gen)
    assert not torch.equal(state, gen.get_state())
    assert stats['noise'] == pytest.approx(1., abs=1.e-5) and stats['grad_norm'] > 0
    assert model.readout[-1].weight.abs().max() > 0
    assert data.clean.grad is None


def test_schedule_covers_all_conditions_equally():
    expected = {(name, pct, draw): 200 for name in NAMES for pct in SCAN_PERCENT
                for draw in range(TRAIN_GEOMETRIES)}
    assert Counter(map(schedule, range(3600))) == expected
    assert len({seed for scene in NAMES for seed in geometry_draws(scene)}) == len(NAMES)*TRAIN_GEOMETRIES


def test_psnr_is_averaged_by_view_and_trial_before_reporting_retention():
    baseline = {'natural': [[[.01, .001], [.001, .01]]], 'finite': [[[.001, .001]]]}
    result = measured([[[.001, .001]]], baseline['finite'], baseline)
    for r in result.values():
        assert r['delta_db'] == pytest.approx(5.)
        assert r['finite_delta_db'] == pytest.approx(0.)
        r['ideal_delta_db'] = 10.
    summary = summarize([dict(scene='truck', scores={str(k): result for k in SCAN_PERCENT})], 600)
    assert summary['average']['5']['photo']['retained_fraction'] == pytest.approx(.5)


def test_reference_uses_ordered_manifest_names_with_colmap_cameras(tmp_path, monkeypatch):
    rx = make_dataclass('Received', ['power'])(.1)
    z = torch.randn(19, 16)
    names = ('frame_14', 'frame_02')
    views = [(SimpleNamespace(photo_path=tmp_path/(name+'.jpg')), None, None) for name in names]
    data = experiment.ReceiverScene(
        scene=SimpleNamespace(name='truck'), tx=SimpleNamespace(clean=SimpleNamespace(received=z)),
        rx=rx, views=views, view_names=names, archive={'fields': {'attributes': 152}, 'uses': 152},
        noise=torch.randn(4, *z.shape), draws=(1, 2, 3, 4), packet_hash='original', clean=z, basis=None,
        protected={}, training=[], validation=None, transfer={})
    (tmp_path/'truck').mkdir()
    monkeypatch.setattr(experiment, 'replay', lambda *args: (torch.stack([z]*5), {}))
    monkeypatch.setattr(experiment, 'render_paths', lambda _, d, waves, chunk: {
        k: torch.full((len(d.views), len(v), 2), .01).tolist() for k, v in waves.items()})
    monkeypatch.setattr(experiment, 'check_baseline', lambda *args: {})
    args = SimpleNamespace(out=tmp_path, eval_chunk=32)
    experiment.reference(args, None, data)
    saved = json.loads((tmp_path/'truck'/'reference.json').read_text(encoding='utf8'))
    assert saved['views'] == list(names)
    assert experiment.reference(args, None, data) == saved
