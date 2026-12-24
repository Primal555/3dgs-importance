from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, configure_stage
from gaussian_jscc.q1_direction_experiment import set_chunks
from gaussian_jscc.q1_direction_training import visits
from gaussian_jscc.q1_render_sensitivity import Prediction, reallocate, sensitivity_loss
from gaussian_jscc.q1_sensitivity_replay import variants
from gaussian_jscc.q1_sensitivity_training import bypass_visits, configure_optimizers, fit_snapshot
from test_q1_direction_jscc import dry
from test_spatial_content import activate, content
from test_wire_prefix_repair import pair


def test_protocol_and_balanced_bypass():
    *_, plan = dry('sensitivity')
    *_, old = dry('direction')
    cfg = LayerConfig(**plan['channel'])
    assert cfg.q1_render_sensitivity and cfg.learned_q1_direction
    assert cfg.receiver_config() == LayerConfig(**old['channel']).receiver_config()
    assert plan['schedule'] == old['schedule']
    with pytest.raises(ValueError):
        replace(cfg, learned_q1_direction=False)
    for p in plan['schedule']:
        rows = visits(p, 3)
        bypass = bypass_visits(rows)
        for finite in (False, True):
            for mixed in (False, True):
                selected = [flag for (f, m, _), flag in zip(rows, bypass) if (f, m) == (finite, mixed)]
                assert selected == [(j+1) % 8 == 0 for j in range(len(selected))]
        refresh = plan['direction']['independent'][p['phase']+'_visits']
        assert 1 == min(refresh) <= max(refresh) <= len(rows)


def test_quadratic_form_trace_and_invisible_points():
    u = torch.eye(16)[:, :4].expand(1, 3, 16, 4)
    mass = torch.tensor([.4, .2, .15, .05, .2]).expand(1, 3, 5)
    pred = Prediction(u, mass, torch.zeros(1, 3, 1), None)
    active = torch.tensor([[False, True, True]])
    gram = pred.shape_matrix()[active] * 1.e-8
    gram[1] = 0.
    v = torch.nn.functional.normalize(torch.randn(1, 3, 16), dim=-1)
    expected = v[active][0] @ gram[0] @ v[active][0]
    torch.testing.assert_close(pred.sensitivity(v)[active][0], expected, atol=1e-14, rtol=2e-6)
    loss, stats = sensitivity_loss(pred, active, gram)
    assert loss < 1.e-10 and stats['count'] == 1
    assert sensitivity_loss(pred, active, gram*0) is None
    other = pred._replace(basis=u.roll(5, -2))
    assert sensitivity_loss(other, active, gram)[0] > .1


def test_prediction_and_power_use_separate_gradients_and_resume(content):
    base, geom, f, q = content
    cfg = replace(base.layer_config, spatial_variant='split', learned_q1_direction=True,
                  q1_render_sensitivity=True)
    model = LayeredAttributeCodec(base.semantic, cfg)
    model.set_scene_geometry(geom)
    activate(model)
    channel = configure_stage(model, 1, 1.e-4)
    opt = configure_optimizers(model, channel)
    head = model.direction_sender
    estimator = head.estimator
    main = {p for g in channel.param_groups for p in g['params']}
    assert main.isdisjoint(estimator.parameters()) and head.strength.weight in main
    q = q.clamp_max(1)
    data = masked_batch(model, f, q, local_response=True)
    x = data[..., :59], data[..., 59:187], q, 10.
    chunks = []
    with torch.no_grad(), head.route(bypass=True, capture=chunks.append):
        _, _, off = model.forward_cached(*x)
    ids = q.flatten().nonzero().flatten()
    gram = torch.eye(16).repeat(len(ids), 1, 1)*1.e-8
    gram[:, 0, 0] *= 32
    with pytest.raises(ValueError, match='行序'):
        fit_snapshot(estimator, opt, chunks.copy(), gram, ids.flip(0), 42)
    original = estimator.output.weight.detach().clone()
    stats = fit_snapshot(estimator, opt, chunks, gram, ids, 42, batch=1)
    assert stats['basis_grad'] > 0 and not torch.equal(original, estimator.output.weight)
    assert all(p.grad is None for p in main)
    next_opt = configure_optimizers(model, channel, opt.state_dict())
    assert next_opt.state[estimator.output.weight]['step'] == stats['batches']
    pred, _, wire = model.forward_cached(*x)
    torch.testing.assert_close(off['transmitted'], wire['unprotected'])
    assert not wire['transmitted'][q == 0].any()
    assert not torch.equal(wire['unprotected'], wire['transmitted'])
    pred.square().sum().backward()
    assert head.strength.weight.grad.norm() > 0.
    assert all(p.grad is None for p in estimator.parameters())
    assert all(any(p.grad is not None and p.grad.norm() > 0. for p in module.parameters())
               for module in (model.encoders[0], model.decoders[0]))
    with pytest.raises(RuntimeError), head.route(bypass=True):
        raise RuntimeError()
    assert not head.bypass and head.capture is None


@dataclass
class Packet:
    received: torch.Tensor


def test_matched_direction_replay():
    rng = torch.Generator().manual_seed(765)
    z = torch.randn(50, 16, generator=rng)
    u = torch.linalg.qr(torch.randn(50, 16, 4, generator=rng)).Q
    g = torch.rand(50, 4, generator=rng)
    sent = reallocate(z, u, g)
    tx = SimpleNamespace(clean=Packet(sent))
    chunks = [(v, w, h) for v, w, h in zip(z.split(7), u.split(7), g.split(7))]
    first, summary = variants(tx, chunks.copy(), 71, chunk=11)
    second, _ = variants(tx, chunks, 71, chunk=11)
    assert summary['max_error'] < 1e-5 and summary['transferred'] > 0
    assert tx.clean.received is sent and torch.equal(first['off'].clean.received, z)
    for k, item in first.items():
        wave = item.clean.received
        assert torch.equal(wave, second[k].clean.received)
        assert not torch.equal(wave, sent)
        torch.testing.assert_close(wave.norm(dim=-1), z.norm(dim=-1))
    alt = first['random_matched'].clean.received
    torch.testing.assert_close((alt-z).norm(dim=-1), (sent-z).norm(dim=-1), atol=1e-6, rtol=1e-5)


def test_chunk_capacity_uses_free_and_reserved(monkeypatch):
    args = SimpleNamespace()
    opts = SimpleNamespace(arm='sensitivity', memory_fraction=.93, render_blocks=224,
                           eval_blocks=512, probe_blocks=160)
    gpu = torch.device('cuda:0')
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda i: 6000*2**20)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda i: (18000*2**20, 24000*2**20))
    set_chunks(args, opts, gpu)
    full = args.render_blocks
    assert full >= 176 and args.eval_blocks == 512 and args.probe_blocks == 160
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda i: (8000*2**20, 24000*2**20))
    set_chunks(args, opts, gpu)
    assert 16 <= args.render_blocks < full
    assert 16 <= args.eval_blocks < 512 and 16 <= args.probe_blocks < 160
