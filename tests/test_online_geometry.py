"""Online JSCC checks without checkpoints, a renderer or scene files."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.data import Geometry
from gaussian_jscc.online_geometry import OnlineGeometry, STAGES
from gaussian_jscc.online_geometry_scene import (BLOCK, Packet, Source, _decode_batches, layout,
                                                  render_gradient)
from gaussian_jscc.online_geometry_training import parse_args, save, visit
from gaussian_jscc.receiver_risk_experiment import decode_window, transmit
from gaussian_jscc.render_objective import MultiViewRenderTask
from gaussian_jscc.shared_displacement import decide, footprint
from gaussian_jscc.sibling_position_channel import analyze


@pytest.fixture
def signals():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(15)
        model = OnlineGeometry()
        counts = np.array([211, 177, 206, 191, 75, 203])
        geom = Geometry([-8., -4., -6.], [12., 10., 14.], 16)
        values = np.random.default_rng(8).random((counts.sum(), 3))
        gains = torch.ones(len(counts), 3)
    return model, (values, counts, geom, gains, 7.23, 23000)


def test_old_and_new_receivers_agree(signals):
    model, args = signals
    values, counts, geom, gains, db, seed = args
    prior = dict(mean=model.mean, std=model.std)
    lower = ((model.ranges, model.scale, model.third, prior), model.net, model.heads)
    receivers = (lower, model.local, model.scale_context, model.tree, model.frame_curve)
    upper = model.center, model.ranges, model.head, model.fine
    with torch.no_grad():
        rx = model(*args)
        truth = analyze(values, counts)[:8]
        signal = transmit(lower, truth, counts, db, seed)
        x, c, _, _, world, fields = decode_window(Path('.'), receivers, values, counts, geom, db,
                                                  seed, rx.power, truth, signal, shared=True, upper=upper)
        support = footprint(world.rows, world.weights, len(world.scale))
        _, screened, gate = decide(x, c, support, world.scale, model.ranker, model.gate)
        target = torch.tensor(values, dtype=torch.float32)*geom.span + geom.lower
        torch.testing.assert_close(rx.xyz(rx.unit), target + world.errors(screened-c[:, 0]), atol=1e-5, rtol=0.)
        torch.testing.assert_close(rx.xyz(rx.local), target + world.reference, atol=1e-5, rtol=0.)
        torch.testing.assert_close(rx.acceptance, gate.mean())
    assert rx.fields == dict(fields, pilot=32, gain=3*2*gains.numel())


@torch.no_grad()
def test_detail_batch_preserves_reception_and_noise(signals):
    model, args = signals
    model.detail_nodes = 32
    reference = model(*args)
    model.detail_nodes = 16384
    actual = model(*args)
    assert actual.fields == reference.fields and actual.power == reference.power
    torch.testing.assert_close(actual.gains, reference.gains, atol=0., rtol=0.)
    torch.testing.assert_close(actual.unit, reference.unit, atol=1e-6, rtol=0.)
    model.detail_nodes = 48
    with pytest.raises(ValueError, match='32'):
        model(*args)


def test_stages_and_replay(signals):
    model, args = signals
    baseline = None
    for stage in STAGES:
        params = model.stage(stage)
        assert all(t.grad is None for t in model.parameters())
        rx = model(*args)
        if baseline is not None:
            torch.testing.assert_close(baseline, rx.unit.detach(), rtol=0., atol=0.)
        baseline = rx.unit.detach()
        (rx.unit.square().mean()+rx.log_range_mse).backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
        for part, expected in [(model.gate, stage != 'codec'), (model.net, stage != 'receiver'),
                               (model.ranges.sender, stage != 'receiver'),
                               (model.heads, stage != 'receiver'), (model.frame_curve, False),
                               (model.gain_curve, False), (model.fine.precision, True)]:
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters()) == expected
    with torch.no_grad():
        other = model(*args[:-1], args[-1]+64)
        assert not torch.equal(other.unit, baseline)


def test_sampling_and_validation_separation():
    args = parse_args(['--check', '--blocks', '4', '--views-per-step', '3'])
    scene = Source('s', None, np.zeros((BLOCK*2048, 3), dtype=np.int32), Geometry([0]*3, [1]*3, 16), 3,
                   dict(train_view_names=list(range(100)), validation_view_names=list(range(100, 132))), None)
    slots = [visit(scene, 'codec', 0, args, (v, 5.)) for v in range(16)]
    assert all(0 <= s.start % 128 <= 40-args.blocks for s in slots)
    held = {s.start+j for s in slots for j in range(s.blocks)}
    samples = [visit(scene, 'codec', j, args) for j in range(128)]
    assert len({s.draw for s in samples}) == len(samples)
    for j, spec in enumerate(samples):
        assert spec == visit(scene, 'codec', j, args)
        assert 80 <= spec.start % 128 <= 128-args.blocks
        assert not held.intersection(range(spec.start, spec.start+spec.blocks))
        assert 5 <= spec.snr <= 15 and spec.draw not in {s.draw for s in slots}
    a, b = [visit(scene, 'render', 0, args, (0, db)) for db in (5., 15.)]
    assert (a.start, a.blocks, a.draw, a.layout, a.views) == (0, scene.blocks, b.draw, b.layout, b.views)
    assert not set(a.views).intersection(visit(scene, 'render', 0, args).views)
    _, q = layout(scene, 0, 4, samples[0].layout)
    assert (q.amax(1) == 3).all() and q.min() == 0
    assert not torch.equal(q, layout(scene, 0, 4, samples[1].layout)[1])


def test_checkpoint_roundtrip(tmp_path, signals):
    model, _ = signals
    path = tmp_path/'latest.pt'
    optimizer = torch.optim.AdamW(model.stage('receiver'), lr=1e-4)
    save(path, model, optimizer, 'receiver', 250, {'seed': 42})
    resumed = torch.load(path, weights_only=True, map_location='cpu')
    assert resumed['stage'] == 'receiver' and resumed['step'] == 250
    assert not (tmp_path/'latest.tmp').exists()
    other = OnlineGeometry()
    other.load_state_dict(resumed['geometry'])
    opt = torch.optim.AdamW(other.stage('receiver'))
    opt.load_state_dict(resumed['optimizer'])
    assert opt.param_groups[0]['lr'] == 1e-4


def test_streamed_gradient_matches_end_to_end():
    class Attributes:
        attr_mean = torch.zeros(11)
        attr_std = torch.ones(11)

        def set_scene_geometry(self, geom):
            self.semantic = self

        def receive(self, z, gains, q, xyz, snr, noise_variance):
            return xyz.square()+z[:, :, :3], None

        def decode(self, y, live, xyz):
            extra = y.new_ones((*xyz.shape[:2], 8))
            return torch.cat((xyz, y, extra), dim=-1)

    class Probe(MultiViewRenderTask):
        def _terms(self, scene):
            yield scene.square().mean()
            yield scene.mean().square()

    attr = Attributes()
    counts = np.array([7, 16, 2, 15, 5])
    n = int(counts.sum())
    packet = Packet(None, counts, None, torch.ones(n, dtype=torch.long), torch.rand(n, 16), 8*n)
    rx = SimpleNamespace(frame=torch.tensor([-1., 0., 1., 4., 5., 6.]), power=.1,
                         gains=torch.ones(len(counts), 3), unit=torch.rand(n, 3, requires_grad=True))
    probe = Probe([0, 1], None, 3)
    scene = torch.cat([r for _, _, r in _decode_batches(attr, packet, rx, 5, rx.unit)])
    expected = probe(scene)
    grad = torch.autograd.grad(expected, rx.unit)[0]
    loss, actual = render_gradient(attr, packet, rx, 2, probe)
    torch.testing.assert_close(loss, expected.detach())
    torch.testing.assert_close(actual, grad)
    assert rx.unit.grad is None


def test_interrupted_run_replays_exact_visits(monkeypatch, tmp_path):
    # Exercise the loop and optimizer state with a scalar fixture, never a real JSCC fit.
    from gaussian_jscc import online_geometry_training as training

    class Scalar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.))

        def stage(self, name):
            return list(self.parameters())

    scenes = [SimpleNamespace(name=name, blocks=2048) for name in ('a', 'b')]
    calls = []
    fail = [False]

    def fake_pass(model, attribute, scene, stage, spec, args, views):
        calls.append((stage, spec))
        if fail[0] and len(calls) == 4:
            raise InterruptedError()
        (model.scale*spec.snr/32.).square().backward()
        return dict(world_rmse=float(model.scale.detach()), draw=spec.draw)

    monkeypatch.setattr(training, 'restore', lambda *a: (Scalar(), SimpleNamespace(identity=lambda: 'a'), ['a','b']))
    monkeypatch.setattr(training, 'sources', lambda *a: scenes)
    monkeypatch.setattr(training, 'train_pass', fake_pass)
    monkeypatch.setattr(training, 'evaluate', lambda *a: dict(world_rmse=0.))
    initial = tmp_path/'stub'
    initial.write_text('stub')
    flags = ['--device', 'cpu', '--codec-steps', '4', '--receiver-steps', '2', '--render-steps', '0',
             '--save-every', '2', '--validate-every', '3', '--validation-windows', '1',
             '--validation-snr', '7.', '--initial', str(initial), '--threads', str(torch.get_num_threads())]
    complete, interrupted = tmp_path/'complete', tmp_path/'interrupted'
    training.run(parse_args(flags+['--out', str(complete)]))
    expected = calls.copy()
    calls.clear()
    fail[0] = True
    flags += ['--out', str(interrupted)]
    with pytest.raises(InterruptedError):
        training.run(parse_args(flags))
    fail[0] = False
    calls.clear()
    with pytest.raises(ValueError, match='configuration'):
        training.run(parse_args(flags+['--resume', '--seed', '1']))
    training.run(parse_args(flags+['--resume']))
    assert calls == expected[2:]
    for file in ('codec.pt', 'receiver.pt', 'latest.pt'):
        a, b = [torch.load(p/file, weights_only=True) for p in (complete, interrupted)]
        torch.testing.assert_close(a['geometry'], b['geometry'], atol=0., rtol=0.)
        assert a['step'] == b['step']
    assert (interrupted/'validation.jsonl').read_bytes() == (complete/'validation.jsonl').read_bytes()
    assert len((interrupted/'training.jsonl').read_text().splitlines()) == 6
