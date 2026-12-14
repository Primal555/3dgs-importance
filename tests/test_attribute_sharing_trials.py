import copy
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import attribute_sharing_trials as trials
from gaussian_jscc.attribute_sharing_experiment import restore, weights
from gaussian_jscc.attribute_sharing_refinement import READERS, configure
from gaussian_jscc.modular_experiment import json_write
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.semantic_attribute_codec import fit_loss_scales
from test_attribute_residual_sharing import case, enable
from test_semantic_attribute_controls import synthetic_render


def batch(case):
    arms, scene, _ = case
    m = arms['residual']
    enable(m)
    m.eval().requires_grad_(False)
    f = scene.groups[0]
    q = torch.tensor([[1, 2, 1, 0, 2, 1, 1, 2], [1, 2, 1, 2, 1, 1, 0, 2]])
    xyz = delivered_positions(f[..., :3], q, m.cfg)
    y = m.semantic.encode(f, q > 0).detach()
    return m, f, y, q, xyz


@pytest.mark.parametrize('clean', (False, True))
def test_exact_start_and_trainable_paths(case, clean):
    m, f, y, q, xyz = batch(case)
    z, gain = m.encode(y, q, 10., xyz=xyz)
    rx = m.transmit(z, 10., noiseless=clean)
    var = 0. if clean else .05
    old = m.receive(rx, gain, q, xyz, 10., noise_variance=var)[0]
    for variant in READERS:
        model = configure(copy.deepcopy(m), variant)
        c, g = model.encode(y, q, 10., xyz=xyz)
        assert torch.equal(z, c) and torch.equal(gain, g)
        new = model.receive(rx, g, q, xyz, 10., noise_variance=var)[0]
        assert torch.equal(old, new)
        (new[q == 1]-y[q == 1]).square().mean().backward()
        assert all(p.requires_grad == n.startswith('rx.') for n,p in model.named_parameters())
        if variant != 'continued':
            for block in model.rx.refinements:
                assert block.increment.weight.grad.abs().sum() > 0
                if hasattr(block, 'pair'):
                    assert block.pair.out.weight.grad.abs().sum() > 0
                if hasattr(block, 'agreement'):
                    assert block.agreement.adjust[-1].weight.grad.abs().sum() > 0
        torch.optim.Adam(model.rx.parameters()).step()
        after = model.receive(rx, g, q, xyz, 10., noise_variance=var)[0]
        assert torch.equal(old[q != 1], after[q != 1])
        assert not torch.equal(old[q == 1], after[q == 1])
        assert torch.equal(z, model.encode(y, q, 10., xyz=xyz)[0])


def test_route_only_changes_actual_q2_suffix_and_preserves_deployment(case, tmp_path):
    m, f, y, q, xyz = batch(case)
    model = configure(copy.deepcopy(m), 'agreement', joint=True, route=True)
    plain, scale = m.encode(y, q, 10., xyz=xyz)
    z, g = model.encode(y, q, 10., xyz=xyz)
    torch.testing.assert_close(plain, z, rtol=0., atol=0.)
    assert torch.equal(scale, g)
    gen = torch.Generator().manual_seed(1100)
    _, pred, _ = model.forward_cached(f, y, q, 10., generator=gen)
    (pred[q == 1]-y[q == 1]).square().mean().backward()
    assert all(r.score.weight.grad.abs().sum() > 0 for r in model.tx.routes)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    torch.optim.Adam(model.parameters()).step()
    z, g = model.encode(y, q, 10., xyz=xyz)
    assert torch.equal(plain[..., :16], z[..., :16]) and torch.equal(scale[:, 0], g[:, 0])
    assert not torch.equal(plain[..., 16:], z[..., 16:])
    assert z.square().sum() <= model.symbol_mask(q, z.shape[-1]).sum()/2
    for level in (1, 2):
        uniform = torch.where(q > 0, level, q)
        z, g = model.encode(y, uniform, 10., xyz=xyz)
        assert torch.equal(z, m.encode(y, uniform, 10., xyz=xyz)[0])
        assert torch.equal(model.receive(z, g, uniform, xyz, 10.)[0],
                           m.receive(z, g, uniform, xyz, 10.)[0])
    restored = configure(copy.deepcopy(m), 'agreement', joint=True, route=True)
    restore({'r':restored}, weights({'r': model}))
    assert restored.identity() == model.identity()
    _, scene, _ = case
    nonempty = q.clamp_min(1)
    signal = model.semantic.encode(f, nonempty > 0).detach()
    size, costs = export_packet(model, scene, [torch.cat((f, signal), -1)], [nonempty],
                                10., 42, tmp_path/'packet')
    assert size['payload_complex_symbols'] == (nonempty == 1).sum()*8+(nonempty == 2).sum()*24
    assert costs['total_channel_uses'] == size['payload_complex_symbols']+costs['side_channel_uses']
    assert torch.equal(receive_packet(restored, tmp_path/'packet'), receive_packet(model, tmp_path/'packet'))


def test_interrupted_queue_uses_only_validation_for_joint_selection(case, tmp_path, monkeypatch):
    arms, scene, settings = case
    m = arms['residual']
    enable(m)
    m.requires_grad_(False)
    scene.record['train_view_names'] = [c.image_name for c in scene.cameras]
    scene.test_cameras = scene.cameras
    settings.views_per_step = 2
    settings.trials = 2
    parent = dict(render_stability={'render_parameter_grad_limit': 24., 'bin_budget_bytes': 1<<28},
                  selected_scenes=[dict(name='unit', role='train')])
    base = dict(scenes=['unit'], objective={}, trials=2, views=2, seed=42, snr=10., side='unit',
                schedule=[dict(level=2, phase=p, steps=4, clean=1, lr=.001) for p in ('bootstrap','render')])
    source, out = tmp_path/'source', tmp_path/'runs'
    (source/'checkpoints').mkdir(parents=True)
    (source/'checkpoints/final.pt').write_bytes(b'fixture')
    monkeypatch.setattr(trials, 'source_run', lambda *_: (arms['hold'], m, parent, settings,
                                                        fit_loss_scales([scene.raw]), base))
    monkeypatch.setattr(trials, 'endpoint_scene', lambda *a, **kw: scene)
    monkeypatch.setattr(trials, 'stable_rasterization', lambda *_: nullcontext())
    def measure(raw, *_):
        quality = float(raw.mean())
        return dict(source_psnr=quality, photo_psnr=quality, views=[{'view': 'unit'}])
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render), \
            patch('gaussian_jscc.attribute_sharing_evaluation.measure', side_effect=measure), \
            patch.object(torch.nn.Module, 'cuda', lambda self: self):
        for stage in trials.STAGES:
            trials.run_stage(source, out, stage)
            log = (out/stage/'loss.jsonl').read_text().splitlines()
            assert len(log) == 8
            record = trials.read(out/stage/'validation_summary.json')
            for name in trials.STAGES[stage]:
                assert name in record['paired']
            if stage == '01_increment':
                trials.run_stage(source, out, stage)
                assert log == (out/stage/'loss.jsonl').read_text().splitlines()
        chosen, scores = trials.select_reader(out)
        assert set(scores) == {'start', *READERS}
        assert trials.read(out/'04_route/plan.json')['initial'] == chosen
        for reader in READERS:
            with patch.object(trials, 'select_reader', return_value=(reader, scores)):
                pair, _, _ = trials.build_stage(m, out, '04_route')
                for n, p in pair['joint'].named_parameters():
                    assert torch.equal(p, pair['route'].get_parameter(n))
        bad = trials.read(out/'02_pair/validation_final/unit/A1B2/awgn_0.json')
        bad['seed'] += 1
        json_write(out/'02_pair/validation_final/unit/A1B2/awgn_0.json', bad)
        with pytest.raises(ValueError, match='对照样本'):
            trials.paired_report(out,'03_agreement',record, validation=True, selected='start')
