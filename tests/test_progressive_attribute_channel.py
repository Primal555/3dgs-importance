"""Real codecs on CPU: nested prefixes, VJPs, wire reconstruction and exact resume."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from test_semantic_attribute_controls import (model_data, build_fixture, options, synthetic_render,
    cameras, Reference)
from gaussian_jscc import semantic_attribute_experiment as semantic_entry
from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.data import to_raw
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import (EIGHT_RATES, THREE_RATES, LayerConfig, LayeredAttributeCodec,
    configure_stage, frozen_digest, state_digest, load_semantic_slot)
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.progressive_attribute_evaluation import decode_cached, assess
from gaussian_jscc.progressive_render_precoding import RenderShapePrecoding
from gaussian_jscc.progressive_shape_supervision import ShapeTeacher, ShapeRenderTask, ellipse_distortion, visible_mass
from gaussian_jscc.progressive_shape_precoding import ShapePrecoding
from gaussian_jscc.progressive_attribute_supervision import FIELDS, WEIGHTS, attribute_errors, fit_color_scales, grouped_objective
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY, fit_loss_scales
from gaussian_jscc.training import full_scene_step
from gaussian_jscc.perceptual_objective import PerceptualImageObjective, PerceptualMultiViewRenderTask


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1); torch.manual_seed(34)


def fixture(arm='split128', rates=EIGHT_RATES):
    semantic, raw, geometry, f, active = model_data(arm)
    active[1, -2:] = False
    f = f.masked_fill(~active[..., None], 0)
    model = LayeredAttributeCodec(semantic, LayerConfig(rates=rates, hidden=16, neighbor_hidden=8, neighbors=3))
    model.set_scene_geometry(geometry)
    with torch.no_grad():
        y = model.semantic.encode(f, active)
    return model, geometry, f, y, active


@pytest.mark.parametrize('arm', ['amplitude', 'covariance', 'combined'])
def test_tier_protection_energy_prefix_and_receiver_adaptation(arm):
    from gaussian_jscc.progressive_symbol_protection import ProtectedCodec
    base, geom, features, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    prior = dict(mean=torch.linspace(-.2,.2,96), covariance=torch.eye(96,dtype=torch.double))
    model = ProtectedCodec(base, arm, prior)
    model.set_scene_geometry(geom)
    q = 3*active.long()
    full, scales = base.encode(latent, q, 10.)
    if arm in ('amplitude', 'combined'):
        with torch.no_grad():
            for param in model.logits:
                param.copy_(torch.linspace(-.6,.6,len(param)))
    for tier in (1,2,3):
        adam = model.optimizer(tier, 1e-5)
        tiers = q.clamp_max(tier)
        code, scale = model.encode(latent, tiers, 10.)
        full_code, _ = model.encode(latent, q, 10.)
        assert torch.equal(code, full_code[..., :model.prefix_widths[tier]])
        assert torch.equal(scale,scales[:,:tier])
        for lo,hi in zip(model.prefix_widths[:tier],model.prefix_widths[1:tier+1]):
            torch.testing.assert_close(code[...,lo:hi].square().sum((1,2)),
                                       full[...,lo:hi].square().sum((1,2)))
        if arm in ('amplitude', 'combined'):
            torch.testing.assert_close(model.transform_segments(code,tiers,True),full[...,:code.shape[-1]])
        else:
            assert torch.equal(code, full[...,:code.shape[-1]])
        model.path = 'awgn'
        value, _, _ = model.forward_cached(features,latent,tiers,10.)
        adam.zero_grad()
        value.square().mean().backward()
        assert any(p.grad is not None for p in model.decoders[tier-1].parameters())
        if arm in ('amplitude', 'combined'):
            assert model.logits[tier-1].grad.norm() > 0
        adam.step()
        assert all(p.grad is None for p in model.sender_prefix.parameters())


def test_combined_prior_and_receive_order_match_direct_shaped_codewords():
    from gaussian_jscc.progressive_covariance_receiver import coefficients
    from gaussian_jscc.progressive_symbol_protection import ProtectedCodec, refresh_filter
    base, geom, features, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model = ProtectedCodec(base,'combined',dict(mean=torch.zeros(96),covariance=torch.eye(96)))
    model.set_scene_geometry(geom)
    q = 3*active.long()
    with torch.no_grad():
        for param in model.logits:
            param.copy_(torch.linspace(-.9,.9,len(param)))
        signal, scales = base.encode(latent,q,10.)
        shaped, _ = model.encode(latent,q,10.)
        # Use unequal scene sizes (last block is padded) and equal scene weights.
        bank, means, seconds = [], [], []
        for code, wire, mask in zip(signal.double(),shaped.double(),active,strict=True):
            x = code[mask]
            bank.append((x.sum(0)[None], (x.T @ x)[None], len(x)))
            z = wire[mask]
            means.append(z.mean(0))
            seconds.append(z.T @ z / len(z))
        mean = torch.stack(means).mean(0)
        prior = dict(mean=mean,covariance=torch.stack(seconds).mean(0)-torch.outer(mean,mean))
        for tier,width in enumerate(model.prefix_widths[1:],1):
            refresh_filter(model,bank,tier,10.)
            mu,_,matrix = coefficients(prior,width,.05,'cpu')
            torch.testing.assert_close(getattr(model,f'mean_{tier}'),mu,atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(getattr(model,f'filter_{tier}'),matrix,atol=2e-6,rtol=1e-5)
            tiers = q.clamp_max(tier)
            xyz = delivered_positions(features[...,:3],tiers,model.cfg)
            noisy = shaped[...,:width]+torch.randn_like(shaped[...,:width])*.2
            filtered = ((noisy-mu) @ matrix+mu).masked_fill(~active[...,None],0.)
            expected = model.transform_segments(filtered,tiers,True)
            model.path = 'awgn'
            got,_ = model.receive(noisy,scales[:,:tier],tiers,xyz,10.)
            ref,_ = base.receive(expected,scales[:,:tier],tiers,xyz,10.)
            torch.testing.assert_close(got,ref)
            model.path = 'finite_noiseless'
            got,_ = model.receive(shaped[...,:width],scales[:,:tier],tiers,xyz,10.)
            ref,_ = base.receive(signal[...,:width],scales[:,:tier],tiers,xyz,10.)
            torch.testing.assert_close(got,ref)


def test_deeper_q3_preserves_initial_codewords_decoding_and_archived_adam():
    from gaussian_jscc.progressive_receiver_trials import deepen_q3
    base, _, _, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    optim = configure_stage(base, 3, 1e-4)
    for param in (p for p in base.parameters() if p.requires_grad):
        param.grad = torch.randn_like(param)
    optim.step()
    rng = torch.get_rng_state()
    deep, state = deepen_q3(base, optim.state_dict(), seed=42, lr=1e-4)
    assert torch.equal(torch.get_rng_state(), rng)
    assert 'q3_decoder_extra_hidden' not in base.layer_config.receiver_config()
    assert LayerConfig(**deep.layer_config.receiver_config()) == deep.layer_config
    restored = configure_stage(deep, 3, 1e-4)
    restored.load_state_dict(state)
    original = dict(base.named_parameters())
    for name, param in deep.named_parameters():
        if name in original and param.requires_grad:
            for key, moment in optim.state[original[name]].items():
                assert torch.equal(restored.state[param][key], moment)
        else:
            assert param not in restored.state
    for tier in (1, 2, 3):
        q = tier * active.long()
        symbols, scales = base.encode(y, q, 10.)
        new_symbols, new_scales = deep.encode(y, q, 10.)
        assert torch.equal(new_symbols, symbols) and torch.equal(new_scales, scales)
        for noiseless in (True, False):
            received = base.transmit(symbols, 10., noiseless=noiseless)
            before, _ = base.receive(received, scales, q, None, 10.)
            after, _ = deep.receive(received, scales, q, None, 10.)
            assert torch.equal(before, after)
    after.square().mean().backward()
    assert torch.count_nonzero(deep.decoders[2].extra_block[-1].weight.grad) > 0


def test_received_covariance_uses_marginal_prefix_and_bypasses_noiseless():
    from gaussian_jscc.progressive_covariance_receiver import coefficients, filter_symbols
    cov = torch.tensor([[2., 1., 1.5], [1., 2., -.5], [1.5, -.5, 6.]], dtype=torch.double)
    prior = dict(mean=torch.tensor([1., -1., 5.]), covariance=cov)
    coeff = coefficients(prior, 2, 1., 'cpu')
    mean, scalar, matrix = coeff
    assert torch.allclose(scalar, torch.tensor(2./3))
    expected = cov[:2,:2] @ torch.linalg.inv(cov[:2,:2]+torch.eye(2))
    torch.testing.assert_close(matrix, expected.float())
    signal = torch.tensor([[[2., 3.], [0., 0.]]])
    q = torch.tensor([[1, 0]])
    for mode in ('scalar', 'covariance'):
        assert filter_symbols(signal,q,mode=mode,coeff=coeff,noiseless=True) is signal
        out = filter_symbols(signal,q,mode=mode,coeff=coeff,noiseless=False)
        assert not out[0,1].any()
        truth = (signal[0,0]-mean) @ matrix if mode=='covariance' else (signal[0,0]-mean)*scalar
        torch.testing.assert_close(out[0,0], mean+truth)


def test_segment_restoration_removes_only_the_selected_noise():
    from gaussian_jscc.progressive_segment_noise_check import decode_variants, encode_batches, received_variants
    model, geometry, features, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model.eval()
    q = 3 * active.long()
    scene = SimpleNamespace(geometry=geometry)
    cached = [torch.cat((features, latent), -1)]
    batches = encode_batches(model, scene, cached, [q], 10.)
    signal = batches[0][0]
    seed = 1042
    noise = model.transmit(torch.zeros_like(signal), 10., generator=torch.Generator().manual_seed(seed))
    variants = dict(received_variants(signal, noise, model.prefix_widths))
    full = model.transmit(signal, 10., generator=torch.Generator().manual_seed(seed))
    torch.testing.assert_close(variants['full_awgn'], full, atol=0, rtol=0)
    for level, (a, b) in enumerate(zip(model.prefix_widths, model.prefix_widths[1:]), 1):
        fixed = variants[f'restore_segment_{level}']
        assert torch.equal(fixed[..., a:b], signal[..., a:b])
        assert torch.equal(fixed[..., :a], full[..., :a])
        assert torch.equal(fixed[..., b:], full[..., b:])
    expected, _ = decode_cached(model, scene, cached, [q], 10., seed)
    actual = decode_variants(model, scene, batches, 10., seed)
    torch.testing.assert_close(actual['full_awgn'], expected, atol=0, rtol=0)


def test_finite_anchor_accumulates_weighted_render_gradient_without_drawing_noise():
    from gaussian_jscc.progressive_q3_finite_anchor import finite_update, q3_gradient
    model, geometry, features, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    configure_stage(model, 3, 1e-4)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    raw = to_raw(features[active], geometry, model)
    scene = SimpleNamespace(geometry=geometry, groups=[features], group_ids=[ids], raw=raw,
                            degree=3, white_background=False)
    settings = SimpleNamespace(snr=10., seed=42)
    window = cameras('tiny')[:2]
    reference = Reference(raw)
    weight = 0.3
    q = 3 * active.long()
    pred, _, _ = model.forward_cached(features, latent, q, 10., noiseless=True)
    reconstruction = to_raw(pred[active], geometry, model)
    terms = [(synthetic_render(reconstruction, c)-reference.get(c, 'cpu')).square().mean() for c in window]
    expected_loss = torch.stack(terms).mean() * weight
    expected_loss.backward()
    expected = q3_gradient(model)
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(2)
    rng = torch.get_rng_state()
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        actual, unweighted = finite_update(model, scene, window, settings, [(latent, None)], reference, weight)
    assert torch.equal(torch.get_rng_state(), rng)
    assert actual == pytest.approx(float(expected_loss.detach()))
    assert actual == pytest.approx(weight*unweighted)
    torch.testing.assert_close(q3_gradient(model), expected*3, rtol=2e-5, atol=1e-8)


def test_q3_noisy_anchor_uses_same_packet_and_only_updates_channel_decoder():
    from gaussian_jscc.progressive_attribute_joint import update
    from gaussian_jscc.progressive_q3_receiver_anchor import receiver_adam_state
    from gaussian_jscc.progressive_receiver_trials import trainable_parameters

    model, geometry, features, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    original = configure_stage(model, 3, 1e-4)
    for i, parameter in enumerate(original.param_groups[0]['params'], 1):
        parameter.grad = torch.full_like(parameter, float(i))
    original.step()
    archived = receiver_adam_state(original.state_dict(), model)
    optimizer = trainable_parameters(model, 3, 1e-4, receiver_only=True)
    optimizer.load_state_dict(archived)
    assert [name for name, p in model.named_parameters() if p.requires_grad] == [
        name for name, _ in model.named_parameters() if name.startswith('decoders.2.')]
    for parameter in model.decoders[2].parameters():
        torch.testing.assert_close(optimizer.state[parameter]['exp_avg'], original.state[parameter]['exp_avg'])
    frozen = frozen_digest(model)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    raw = to_raw(features[active], geometry, model)
    window = cameras('tiny')
    scene = SimpleNamespace(geometry=geometry, groups=[features], group_ids=[ids], raw=raw,
                            cameras=window, reference=Reference(raw), degree=3, white_background=False)
    settings = SimpleNamespace(snr=10., seed=42)
    teacher_raw = raw.clone()
    teacher_raw[:, 11:14] += 0.1
    teacher = Reference(teacher_raw)
    weights = dict(latent_weight=1., ssim_weight=1/3)
    q = 3 * active.long()
    with torch.no_grad():
        packet = model.encode(latent, q, settings.snr)
    before = torch.get_rng_state()
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        control, base = update(model, scene, 3, 1, window, settings, render_weights=weights,
                               frozen_inputs=[(latent, None)])
        after = torch.get_rng_state()
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(before)
        treatment, changed = update(model, scene, 3, 1, window, settings, render_weights=weights,
                                    frozen_inputs=[(latent, None)], noisy_anchor=teacher, noisy_anchor_weight=.3)
    assert torch.equal(torch.get_rng_state(), after)
    assert treatment-control == pytest.approx(.3*changed['noisy_anchor_rgb_mse'], abs=1e-6)
    assert changed['latent_loss'] == base['latent_loss']
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    optimizer.step()
    assert frozen_digest(model) == frozen
    with torch.no_grad():
        for expected, actual in zip(packet, model.encode(latent, q, settings.snr), strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize('semantic_direction,equivalent', [([2., 0.], True), ([0., 1.], False)])
def test_codeword_teacher_direction_and_shared_strength_calibration(semantic_direction, equivalent):
    from copy import deepcopy
    from gaussian_jscc.progressive_q3_receiver_anchor import calibrate, set_ratio

    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.Adam(model.parameters())
    device = torch.device('cpu')
    history = [dict(step=i, scene='truck' if i % 2 == 0 else 'playroom', loss=1., latent_loss=0.)
               for i in range(4)]

    def replay(row, weight, direction):
        torch.rand(1)
        p = model.weight.flatten()
        delta = p - p.detach()
        loss = 1. + delta.sum() + weight * (1. + delta @ p.new_tensor(direction))
        loss.backward()
        return float(loss.detach()), dict(latent_loss=0., noisy_anchor_rgb_mse=1.)

    before = torch.get_rng_state()
    report = calibrate(model, optimizer, device, history, lambda r,w: replay(r,w,[1., 0.]), .25,
                       lambda r,w: replay(r,w,semantic_direction))
    assert torch.equal(before, torch.get_rng_state())
    assert report['equivalent_teachers'] is equivalent
    stronger = set_ratio(deepcopy(report), .50)
    assert stronger['weight'] == pytest.approx(2*report['weight'])
    assert all(r['weighted_anchor_to_awgn_gradient_ratio'] == pytest.approx(.50) for r in stronger['windows'])


def test_extra_eight_symbols_freeze_prefix_and_use_real_wire_budget(tmp_path):
    from dataclasses import replace
    from gaussian_jscc.progressive_rate_extension import check_prefix, extend_codec
    base, geometry, features, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    base.layer_config = replace(base.layer_config, neighbor_mixed_only=True)
    base.neighbor_enabled.fill_(True)
    model = extend_codec(base)
    optimizer = configure_stage(model, 4, .001)
    frozen = frozen_digest(model)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geometry, groups=[features], group_ids=[ids],
                            raw=to_raw(features[active], geometry, model), name='tiny')
    cache = [torch.cat((features, latent), -1)]
    settings = SimpleNamespace(snr=10., seed=42)
    check_prefix(base, model, scene, cache, settings)
    q48, q56 = active.long()*3, active.long()*4
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        _, y, _ = model.forward_cached(features, latent, q56, 10.)
        (y[active]-latent[active]).square().mean().backward()
        optimizer.step()
    assert frozen_digest(model) == frozen
    check_prefix(base, model, scene, cache, settings)
    results = []
    for rate, q in [(48, q48), (56, q56)]:
        folder = tmp_path/str(rate)
        measured, _ = export_packet(model, scene, cache, [q], 10., 1042, folder)
        assert measured['payload_complex_symbols'] == rate*int(active.sum())
        raw, _ = decode_cached(model, scene, cache, [q], 10., 1042)
        torch.testing.assert_close(receive_packet(model, folder), raw, atol=0, rtol=0)
        results.append(measured)
    assert results[0]['xyz_bytes'] == results[1]['xyz_bytes']
    assert results[1]['scale_stream_bytes'] - results[0]['scale_stream_bytes'] == 2*len(ids)


def test_single_rate_initializes_as_clean_and_learns_over_the_same_wire(tmp_path):
    from gaussian_jscc.single_rate_attribute_experiment import prepare_scene, single_codec
    base, geometry, features, _, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model = single_codec(base, 42)
    optimizer = configure_stage(model, 1, .001)
    frozen = frozen_digest(model)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geometry, groups=[features], group_ids=[ids], degree=3,
        white_background=False, raw=to_raw(features[active], geometry, model), name='tiny')
    settings = SimpleNamespace(snr=10., seed=42)
    cache = prepare_scene(model, scene, settings)
    q = active.long()
    initial = to_raw(base.semantic(features, active)[active], geometry, base)
    clean, _ = decode_cached(model, scene, cache['batches'], [q], 10., 1042, clean=True)
    transmitted, _ = decode_cached(model, scene, cache['batches'], [q], 10., 1042, noiseless=True)
    torch.testing.assert_close(clean, initial, atol=0, rtol=0)
    torch.testing.assert_close(transmitted, initial, atol=2e-5, rtol=2e-5)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        feature, target = cache['batches'][0].split([59, 56], dim=-1)
        _, y, _ = model.forward_cached(feature, target, q, 10., noiseless=(step == 0))
        (y[active]-target[active]).square().mean().backward()
        optimizer.step()
    assert frozen_digest(model) == frozen
    for noiseless in (True, False):
        folder = tmp_path/str(noiseless)
        measured, _ = export_packet(model, scene, cache['batches'], [q], 10., 1042, folder, noiseless=noiseless)
        assert measured['payload_complex_symbols'] == 48*int(active.sum())
        raw, _ = decode_cached(model, scene, cache['batches'], [q], 10., 1042, noiseless=noiseless)
        torch.testing.assert_close(receive_packet(model, folder), raw, atol=0, rtol=0)
    scene.val_cameras = cameras('tiny')[:1]
    settings.trials = 1
    settings.grouped_attribute_supervision = False
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        calibrated = assess(model, scene, cache['batches'], settings, tmp_path/'assessment',
                            scope='validation', layers=(1,), paired_reconstruction=True)
        assert calibrated[0]['versus_clean_mse'] == calibrated[0]['source_mse']
        assert calibrated[1]['versus_clean_mse'] == calibrated[1]['source_mse']
        assert calibrated[1]['versus_finite_mse'] > 0
        assert assess(model, scene, cache['batches'], settings, tmp_path/'assessment',
                      scope='validation', layers=(1,), paired_reconstruction=True) == calibrated


def test_shape_supervision_integral_visibility_and_render_gradient():
    from gaussian_jscc.render_objective import MultiViewRenderTask
    from gaussian_jscc.rendering import RenderReference
    a = torch.diag(torch.tensor([4., 1.], dtype=torch.float64))[None]
    b = torch.eye(2, dtype=a.dtype)[None]
    torch.testing.assert_close(ellipse_distortion(a, a), torch.zeros(1, dtype=a.dtype))
    torch.testing.assert_close(ellipse_distortion(a, b), 1-8/(3*torch.sqrt(torch.tensor([10.], dtype=a.dtype))))
    model, geom, f, _, mask = fixture(PRIVATE_ONLY, THREE_RATES)
    clean = to_raw(f[mask], geom, model)
    cam = cameras('tiny')[0]
    mass = torch.linspace(0, 1, len(clean))
    teacher = ShapeTeacher(clean, {str(cam.image_name): mass}, [8, len(clean)-8], 3, False)
    candidate = clean.clone()
    candidate[:, 4] += .2
    candidate[:, 7:11] = candidate[:, 7:11].roll(1, -1)
    candidate[:, 3] -= 2
    candidate[:, 12] += 1
    candidate.requires_grad_()
    coverage = teacher.coverage(candidate, [0, 1], [cam])
    grad, = torch.autograd.grad(coverage, candidate)
    assert coverage > 0 and grad[:, 4:7].norm() > 0 and grad[:, 7:11].norm() > 0
    assert grad[0].count_nonzero() == grad[:, :4].count_nonzero() == grad[:, 11:].count_nonzero() == 0
    def render(raw, camera, *args, colors=None):
        if colors is not None:
            return (colors*mass[:, None]).sum(0)[:, None, None]
        rgb = raw[:, 4:7].square()+raw[:, 7:10]+raw[:, 11:14]+raw[:, 3:4]
        return rgb.T[:, :, None]
    with patch('gaussian_jscc.rendering.render', side_effect=render):
        torch.testing.assert_close(visible_mass(clean, cam, 3, False), mass)
        base = MultiViewRenderTask([cam], RenderReference(clean, 3), 3)
        task = ShapeRenderTask(base, teacher, .25)
        base.backward_scene(candidate)
        baseline = candidate.grad.clone()
        expected, = torch.autograd.grad(task(candidate), candidate)
        task.backward_scene(candidate)
        torch.testing.assert_close(candidate.grad, expected)
        assert torch.equal(candidate.grad[:, :4], baseline[:, :4])
        assert torch.equal(candidate.grad[:, 11:], baseline[:, 11:])
        assert not torch.equal(candidate.grad[:, 4:11], baseline[:, 4:11])


def test_shape_precoding_preserves_wire_prefix_energy_and_paired_noise(tmp_path):
    model, geometry, features, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model.eval().requires_grad_(False)
    q = 3 * active.long()
    data = torch.cat((features, latent), -1)
    symbols, gains = model.encode(latent, q, 10.)
    adjust = ShapePrecoding(model, geometry, blocks_per_solve=1)
    refined = adjust(data, q, symbols, gains, 10., 0)
    split = model.prefix_widths[2]
    assert torch.equal(refined[..., :split], symbols[..., :split])
    assert not refined[~active].any()
    assert not torch.equal(refined[..., split:], symbols[..., split:])
    torch.testing.assert_close(refined[..., split:].square().sum((1, 2)),
                               symbols[..., split:].square().sum((1, 2)), rtol=3e-6, atol=1e-7)
    assert sum(s['shape_after_sum'] for s in adjust.statistics) < sum(s['shape_before_sum'] for s in adjust.statistics)
    assert torch.equal(refined, adjust(data, q, symbols, gains, 10., 0))
    for seed in (1042, 1043):
        baseline = model.transmit(symbols, 10., generator=torch.Generator().manual_seed(seed))
        received = model.transmit(refined, 10., generator=torch.Generator().manual_seed(seed))
        torch.testing.assert_close(received - baseline, refined - symbols, atol=3e-7, rtol=1e-5)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geometry, groups=[features], group_ids=[ids],
                            raw=to_raw(features[active], geometry, model), name='tiny')
    original, corrected = tmp_path/'original', tmp_path/'corrected'
    base_cost = export_packet(model, scene, [data], [q], 10., 1042, original, noiseless=True)
    assert export_packet(model, scene, [data], [q], 10., 1042, corrected,
                         noiseless=True, refine_symbols=adjust) == base_cost
    for name in ('xyz.bin', 'metadata.bin', 'scales.bin'):
        assert (original/name).read_bytes() == (corrected/name).read_bytes()
    assert not torch.equal(receive_packet(model, original), receive_packet(model, corrected))
    assert all(p.grad is None for p in model.parameters())


def test_render_guided_q3_changes_delivered_symbols_using_only_calibration_poses(tmp_path):
    model, geometry, features, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model.eval().requires_grad_(False)
    q, data = 3 * active.long(), torch.cat((features, latent), -1)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    train = [SimpleNamespace(image_name='train_a'), SimpleNamespace(image_name='train_b')]
    test = SimpleNamespace(image_name='unseen')
    scene = SimpleNamespace(geometry=geometry, groups=[features], group_ids=[ids],
                            raw=to_raw(features[active], geometry, model), name='tiny', degree=3,
                            white_background=False, cameras=train, val_cameras=[], test_cameras=[test])

    def render(raw, camera, degree, white_background):
        assert camera in train
        scale = 1. if camera is train[0] else 2.
        # A large color derivative makes a long symbol step overshoot the
        # shape-only render target while leaving its initial residual unchanged.
        return (scale * raw[:, 4:7] + 500 * raw[:, 11:14]).T.unsqueeze(-1)

    adjust = RenderShapePrecoding(model, scene, [data], [q], 10., 1042, steps=3, angle=.5, blocks_per_solve=1)
    with patch('gaussian_jscc.rendering.render', side_effect=render):
        adjust.prepare()
    guide = adjust.guidance
    assert guide['calibration_views'] == ['train_a', 'train_b']
    assert guide['calibration_mse'][guide['selected_step']] < guide['calibration_mse'][0]
    assert any(p['angle'] < .5 for p in guide['proposals'])
    assert all(b < a for a, b in zip(guide['calibration_mse'], guide['calibration_mse'][1:]))
    symbols, gains = model.encode(latent, q, 10.)
    corrected = adjust(data, q, symbols, gains, 10., 0)
    split = model.prefix_widths[2]
    assert torch.equal(corrected[..., :split], symbols[..., :split])
    assert not corrected[~active].any()
    torch.testing.assert_close(corrected[..., split:].square().sum((1, 2)),
                               symbols[..., split:].square().sum((1, 2)), rtol=3e-6, atol=1e-7)
    original, refined = tmp_path/'original', tmp_path/'refined'
    assert (export_packet(model, scene, [data], [q], 10., 1042, original, noiseless=True)
            == export_packet(model, scene, [data], [q], 10., 1042, refined, noiseless=True, refine_symbols=adjust))
    for name in ('xyz.bin', 'metadata.bin', 'scales.bin'):
        assert (original/name).read_bytes() == (refined/name).read_bytes()
    assert not torch.equal(receive_packet(model, original), receive_packet(model, refined))
    assert all(p.grad is None for p in model.parameters())
    scene.test_cameras = [train[0]]
    with pytest.raises(ValueError, match='overlap'):
        adjust.prepare()


@pytest.mark.parametrize('arm,rates', [(arm, EIGHT_RATES) for arm in
    ('shared128', 'shared256', 'split128', 'split256')]+[(PRIVATE_ONLY, THREE_RATES)])
def test_all_semantic_interfaces_and_prefix_invariance(arm, rates):
    model, geometry, f, y, active = fixture(arm, rates)
    layers = len(rates)-1
    q = (torch.arange(16).reshape(2, 8) % layers+1)*active
    with torch.no_grad():
        z, gains = model.encode(y, q, 10.)
        for j in range(1, layers+1):
            capped = q.clamp_max(j)
            short, scales = model.encode(y, capped, 10.)
            torch.testing.assert_close(short, z[..., :2*rates[j]], atol=0, rtol=0)
            torch.testing.assert_close(scales, gains[:, :j], atol=0, rtol=0)
            a = model.forward_cached(f, y, capped, 10., generator=torch.Generator().manual_seed(7))[0]
            side = delivered_positions(f[..., :3], q, model.cfg)
            # Same seed draws a full-slot noise tensor for both paths.
            from gaussian_jscc.codec import channel
            noise = channel(torch.zeros(*q.shape, 64, 2), 10., generator=torch.Generator().manual_seed(7)).flatten(-2)
            yh, _ = model.receive(z[..., :2*rates[j]]+noise[..., :2*rates[j]], gains[:, :j], capped, side, 10.)
            b = model.semantic.decode(yh, active, side)
            torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize('rates', [EIGHT_RATES, THREE_RATES])
def test_stage_optimizer_freezes_lower_layers_and_semantic(rates):
    model, geometry, f, y, active = fixture(rates=rates)
    q = active.long()*2
    with torch.no_grad():
        before = model.forward_cached(f, y, q, 10., generator=torch.Generator().manual_seed(91))[0]
    optimizer = configure_stage(model, 3, 1e-3)
    fixed = frozen_digest(model)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(('encoders.2.', 'decoders.2.')) for n in trainable)
    old = state_digest(model.encoders[2].state_dict())
    for _ in range(2):
        optimizer.zero_grad()
        pred, yh, _ = model.forward_cached(f, y, active.long()*3, 10.)
        (yh[active].square().mean()+pred[active][:, 3:].square().mean()).backward()
        optimizer.step()
    assert frozen_digest(model) == fixed
    assert state_digest(model.encoders[2].state_dict()) != old
    with torch.no_grad():
        after = model.forward_cached(f, y, q, 10., generator=torch.Generator().manual_seed(91))[0]
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    next_optimizer = configure_stage(model, 4, 1e-3)
    assert not next_optimizer.state
    configure_stage(model, len(rates), 1e-3)
    assert all(n.startswith('neighbor.') for n, p in model.named_parameters() if p.requires_grad)


def test_joint_highest_prefix_updates_every_channel_layer():
    model, _, f, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    optimizer = configure_stage(model, 'joint', 1e-3)
    frozen = frozen_digest(model)
    modules = [*model.encoders, *model.decoders]
    before = [state_digest(module.state_dict()) for module in modules]
    pred, yh, _ = model.forward_cached(f, y, active.long()*3, 10.)
    ((yh[active]-y[active]).square().mean()+pred[active][:, 3:].square().mean()).backward()
    optimizer.step()
    assert all(state_digest(module.state_dict()) != digest for module, digest in zip(modules, before))
    assert frozen_digest(model) == frozen
    assert not model.neighbor_enabled


@pytest.mark.parametrize('rates', [EIGHT_RATES, THREE_RATES])
def test_packet_receiver_and_real_serialized_cost(tmp_path, rates):
    model, geometry, f, y, active = fixture('shared256', rates)
    # Valid padding occurs only in the last original block.
    data = torch.cat((f, y), -1)
    ids = torch.arange(16).reshape(2, 8).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geometry, groups=[f], group_ids=[ids],
                            raw=to_raw(f[active], geometry, model), name='tiny')
    layers = len(rates)-1
    q = (torch.arange(16).reshape(2, 8) % layers+1)*active
    symbols = int(torch.tensor(rates)[q].sum())
    for spatial in (False, True):
        model.neighbor_enabled.fill_(spatial)
        root = tmp_path/str(spatial)
        measured, cost = export_packet(model, scene, [data], [q], 10., 101, root)
        expected, _ = decode_cached(model, scene, [data], [q], 10., 101)
        received = receive_packet(model, root)
        torch.testing.assert_close(received, expected, atol=0, rtol=0)
        assert measured['payload_complex_symbols'] == symbols
        assert measured['metadata_bytes'] == (root/'metadata.bin').stat().st_size
        assert cost['total_channel_uses'] == symbols+cost['side_channel_uses']
        from gaussian_jscc.transport import decode_metadata
        header, wire_q = decode_metadata((root/'metadata.bin').read_bytes())
        assert header.get('tier_id_bits', 2) == layers.bit_length() and int(wire_q.max()) == layers
        assert header['config']['rates'] == list(rates)
        # The receiver rejects wrong shared weights and corrupted scale frames.
        original = (root/'scales.bin').read_bytes()
        (root/'scales.bin').write_bytes(original[:-1])
        with pytest.raises(ValueError, match='scale framing'):
            receive_packet(model, root)


def test_matched_symbol_power_prefix_packet_and_gradient(tmp_path):
    base, geometry, f, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    cfg = dict(base.layer_config.to_dict(), symbol_power='matched')
    model = LayeredAttributeCodec(copy.deepcopy(base.semantic), LayerConfig(**cfg))
    model.load_state_dict(base.state_dict(), strict=False)
    model.set_scene_geometry(geometry)
    optimizer = configure_stage(model, 2, 1e-4)
    with torch.no_grad():
        for power in model.symbol_power:
            power.logits.copy_(torch.linspace(-.5, .5, len(power.logits)))
    lower = frozen_digest(model)
    q = (torch.arange(16).reshape(2, 8) % 2 + 1) * active
    data = torch.cat((f, y), -1)
    ids = torch.arange(16).reshape(2, 8).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geometry, groups=[f], group_ids=[ids],
                            raw=to_raw(f[active], geometry, model), name='tiny')
    code, scale = model.encode(y, q, 10.)
    prefix, prefix_scale = model.encode(y, q.clamp_max(1), 10.)
    torch.testing.assert_close(prefix, code[..., :16], atol=0, rtol=0)
    torch.testing.assert_close(prefix_scale, scale[:, :1], atol=0, rtol=0)
    for noiseless in (True, False):
        root = tmp_path / str(noiseless)
        measured, _ = export_packet(model, scene, [data], [q], 10., 101, root,
                                    noiseless=noiseless, condition_snr=5.)
        expected, _ = decode_cached(model, scene, [data], [q], 10., 101,
                                    noiseless=noiseless, condition_snr=5.)
        torch.testing.assert_close(receive_packet(model, root), expected, atol=0, rtol=0)
        assert measured['payload_complex_symbols'] == int(torch.tensor(THREE_RATES)[q].sum())
    model.train()
    power = model.symbol_power[1]
    power.collecting = True
    before = power.second_moment.clone()
    value, _, _ = model.forward_cached(f, y, q, 10.)
    value[active].square().mean().backward()
    assert power.logits.grad.norm() > 0 and power.strength_logit.grad.abs() > 0
    assert torch.equal(before, power.second_moment)
    optimizer.step()
    power.finish_step()
    assert not torch.equal(before, power.second_moment)
    assert frozen_digest(model) == lower


@pytest.mark.parametrize('grouped', [False, True])
def test_full_scene_replay_gradient_matches_direct(grouped):
    model, geometry, f, y, active = fixture(PRIVATE_ONLY, THREE_RATES) if grouped else fixture()
    configure_stage(model, 2, 1e-4)
    other = copy.deepcopy(model)
    raw = to_raw(f[active], geometry, model)
    views = cameras('', split='train')[:2]
    scene = SimpleNamespace(geometry=geometry, degree=3, white_background=False,
                            reference=Reference(raw))
    args = entry.parser().parse_args(['--out', 'unused', '--device', 'cpu'])
    scales = fit_loss_scales([raw])
    if grouped:
        scales.update(fit_color_scales([raw]))
    data = torch.cat((f, y), -1)
    batches = [(data[i:i+1], active[i:i+1].long()*2) for i in range(2)]
    gradients, losses = [], []
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        for net, replay in [(model, True), (other, False)]:
            torch.manual_seed(991)
            objective = PerceptualImageObjective('mse_ssim', args.ssim_weight, 'cpu')
            task = PerceptualMultiViewRenderTask(views, scene.reference, 3, False, objective)
            forward = lambda d, q: entry.batch_objective(net, scene, d, q, views, scales, args,
                                                          grouped_tier=2 if grouped else None)
            if replay:
                loss, _ = full_scene_step(net, batches, geometry, 10., 'awgn', task,
                                          attr_weight=1., batch_forward=forward)
            else:
                outputs = [forward(d, q) for d, q in batches]
                n = sum(len(o[0]) for o in outputs)
                loss = task(torch.cat([o[0] for o in outputs]))+sum(o[1]*len(o[0]) for o in outputs)/n
                loss.backward()
            losses.append(loss.detach())
            gradients.append(torch.cat([p.grad.flatten() for p in net.parameters() if p.requires_grad]))
    torch.testing.assert_close(losses[0], losses[1], atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(gradients[0], gradients[1], atol=2e-6, rtol=2e-4)


def test_local_response_matches_clean_decoder_and_updates_only_active_channel():
    model, geometry, f, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geometry, groups=[f], group_ids=[ids])
    cache = entry.cache_scene(model, scene, local_response=True)
    torch.testing.assert_close(cache['batches'][0], torch.cat((f, y), -1))
    configure_stage(model, 2, 1e-4)
    q = 2*active.long()
    args = entry.parser().parse_args(['--out', 'unused', '--local-response-weight', '0.1'])
    scales = fit_loss_scales([to_raw(f[active], geometry, model)])
    cameras_used = cameras('', split='train')[:2]
    centers = torch.stack([c.camera_center for c in cameras_used])
    probe = {}
    torch.manual_seed(55)
    _, _, terms = entry.batch_objective(model, scene, cache['training_batches'][0], q,
        cameras_used, scales, args, response_centers=centers, response_seed=17, gradient_probe=probe)
    assert probe['response_latent_grad_norm'] > 0 and probe['baseline_latent_grad_norm'] > 0
    with torch.no_grad():
        clean = model.semantic.decode(y, active, delivered_positions(f[..., :3], q, model.cfg))
        torch.manual_seed(55)
        pred, _, _ = model.forward_cached(f, y, q, args.snr)
        views, _ = entry.color_directions(clean[active][:, :3], geometry, centers, 8, 17)
        expected, _ = entry.local_response_loss(pred[active], clean[active], geometry, model, directions=views)
        torch.testing.assert_close(terms['local_response'], expected)
    terms['local_response'].backward()
    for module in (model.encoders[1], model.decoders[1]):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)


@pytest.mark.parametrize('supervise_latent', [False, True])
def test_grouped_supervision_decouples_rgb_and_controls_latent_loss(supervise_latent):
    model, geometry, f, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    source = to_raw(f[active], geometry, model)
    candidate = source.clone()
    candidate[:, 11:14] += .1
    candidate[:, 7:11] *= -1
    directions = torch.nn.functional.normalize(torch.randn(len(source), 4, 3), dim=-1)
    errors = attribute_errors(candidate, source, directions)
    assert all((errors[key] == 0).all() for key in ('shape', 'opacity', 'high_order_rgb'))
    assert (errors['base_rgb'] > 0).all()
    candidate[:, 11:14] = source[:, 11:14]
    candidate[:, 14:] += .1
    errors = attribute_errors(candidate, source, directions)
    assert (errors['base_rgb'] == 0).all() and (errors['high_order_rgb'] > 0).all()

    args = entry.parser().parse_args(['--out', 'unused', '--three-tier-scratch', '--grouped-attribute-supervision'])
    args.grouped_latent_supervision = supervise_latent
    scales = dict(fit_loss_scales([source]), **fit_color_scales([source]))
    tiers = torch.arange(len(source)) % 3 + 1
    loss, _ = grouped_objective(candidate, source, directions, scales, tiers)
    separate = sum(grouped_objective(candidate[tiers == k], source[tiers == k], directions[tiers == k], scales, k)[0]
                   * (tiers == k).float().mean() for k in WEIGHTS)
    torch.testing.assert_close(loss, separate)
    views = cameras('', split='train')[:2]
    scene = SimpleNamespace(geometry=geometry)
    configure_stage(model, 1, 1e-4)
    old = frozen_digest(model)
    data, tiers = torch.cat((f, y), dim=-1), active.long()
    torch.manual_seed(7)
    _, loss, terms = entry.batch_objective(model, scene, data, tiers, views, scales, args, grouped_tier=1)
    assert terms['latent'].requires_grad == supervise_latent
    attrs = sum(WEIGHTS[1][key] * terms[key] for key in FIELDS)
    torch.testing.assert_close(loss, terms['latent'] + .01*attrs if supervise_latent else attrs)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoders[0].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.decoders[0].parameters())
    assert frozen_digest(model) == old
    assert all(p.grad is None for p in model.semantic.parameters())


def test_slot_unfilled_plan_and_reject_unfinished(tmp_path):
    args = entry.parser().parse_args(['--out', str(tmp_path/'absent'), '--dry-run'])
    plan = entry.main(args)
    assert plan['total_updates'] == 6200 and not (tmp_path/'absent').exists()
    three = entry.main(entry.parser().parse_args(['--out', str(tmp_path/'three'), '--dry-run', '--three-tier-scratch']))
    assert three['channel']['rates'] == list(THREE_RATES) and three['total_updates'] == 24750
    assert three['bootstrap_validation_steps'] == [500, 2000, 4000, 8000]
    assert three['semantic_slot']['accepted'] == [PRIVATE_ONLY]
    assert not (tmp_path/'three').exists()
    joint = entry.main(entry.parser().parse_args(['--out', str(tmp_path/'joint'), '--dry-run', '--three-tier-joint']))
    assert joint['channel'] == three['channel'] and joint['total_updates'] == 8250
    assert joint['supervision_per_tier'] == {'bootstrap': 8000, 'render': 250}
    assert joint['trainable_prefixes'] == [8, 24, 48]
    assert joint['bootstrap_validation_steps'] == three['bootstrap_validation_steps']
    assert not (tmp_path/'joint').exists()
    grouped_flags = ['--out', str(tmp_path/'grouped'), '--dry-run', '--three-tier-scratch', '--grouped-attribute-supervision']
    grouped = entry.main(entry.parser().parse_args(grouped_flags))
    assert all(grouped[key] == three[key] for key in ('channel', 'cost_protocol'))
    assert grouped['settings'] == dict(three['settings'], render_steps=500, latent_weight=0., attribute_weight=1.)
    assert grouped['settings']['validate_every'] == 250
    assert [p['steps'] for p in grouped['schedule']] == [8000, 500] * 3
    assert grouped['total_updates'] == 25500
    gated = entry.main(entry.parser().parse_args(grouped_flags + ['--q1-content-gate']))
    assert gated['schedule'] == grouped['schedule'][:2] and gated['total_updates'] == 8500
    assert gated['settings'] == grouped['settings'] and gated['q1_content_gate']['symbols_per_gaussian'] == 8
    average_500 = entry.main(entry.parser().parse_args([
        '--out', str(tmp_path/'average_500'), '--dry-run', '--three-tier-scratch',
        '--render-steps', '500', '--record-symbol-diagnostics']))
    assert average_500['total_updates'] == 25500 and average_500['record_symbol_diagnostics']
    assert average_500['settings'] == dict(three['settings'], render_steps=500)
    assert average_500['objective'] == three['objective']
    explicit = entry.main(entry.parser().parse_args(grouped_flags + ['--render-steps', '250']))
    assert explicit['schedule'] == three['schedule'] and explicit['total_updates'] == 24750
    assert grouped['attribute_supervision']['latent_weight'] == 0.
    assert grouped['attribute_supervision']['attribute_weight']['render'] == 1.
    assert grouped['attribute_supervision']['weights_by_complex_symbols'] == {
        str(symbols): WEIGHTS[i] for i, symbols in enumerate((8, 24, 48), 1)}
    equal = entry.main(entry.parser().parse_args(grouped_flags + ['--equal-attribute-weights']))
    assert equal['settings'] == grouped['settings'] and equal['schedule'] == grouped['schedule']
    assert equal['attribute_supervision']['weights_by_complex_symbols'] == {
        str(symbols): dict.fromkeys(FIELDS, 0.25) for symbols in (8, 24, 48)}
    combined = entry.main(entry.parser().parse_args(grouped_flags + ['--grouped-latent-supervision']))
    assert combined['schedule'] == grouped['schedule']
    assert combined['settings'] == dict(grouped['settings'], latent_weight=1., attribute_weight=.01)
    assert combined['attribute_supervision'] == dict(grouped['attribute_supervision'],
        mode='grouped_attributes_latent_v2', latent_weight=1.,
        attribute_weight=dict(bootstrap=.01, render=.01, neighbor=.01))
    with pytest.raises(ValueError, match='requires --grouped-attribute-supervision'):
        entry.main(entry.parser().parse_args(['--out', str(tmp_path/'invalid'), '--dry-run',
            '--three-tier-scratch', '--grouped-latent-supervision']))
    semantic, _, _, _, _ = model_data()
    path = tmp_path/'early.pt'
    torch.save(dict(family='semantic_attribute_controls_v1', plan=dict(settings=dict(bootstrap_steps=2, render_steps=2)),
                    progress=dict(step=3)), path)
    with pytest.raises(ValueError, match='completed fixed-final'):
        load_semantic_slot(path)


@pytest.mark.parametrize('mode', ['eight', 'three-tier-scratch', 'three-tier-joint',
                                  'grouped-attribute-supervision', 'equal-attribute-weights',
                                  'grouped-latent-supervision', 'q1-content-gate', 'local-response',
                                  'q1-shape-supervision', 'matched-symbol-power'])
def test_training_resume_across_layer_transition(tmp_path, mode):
    # Real source loader, semantic weights, optimizer phases and renderer VJPs.
    # Final digital delivery is tested separately; this test avoids subprocesses.
    def training_render(raw, camera, *values, colors=None, **kw):
        if colors is not None:
            return colors.mean(0)[:, None, None].expand(3, 12, 12)
        return synthetic_render(raw, camera, *values, **kw)
    with patch('gaussian_jscc.rendering.render', side_effect=training_render), \
         patch('gaussian_jscc.rendering.load_cameras', side_effect=cameras), \
         patch('comparison_baselines.run._execute'):
        source, held = build_fixture(tmp_path)
        three = mode != 'eight'
        joint = mode == 'three-tier-joint'
        gated = mode == 'q1-content-gate'
        shaped = mode == 'q1-shape-supervision'
        arm = PRIVATE_ONLY if three else 'split128'
        semantic_args = options(source, held, tmp_path/'semantic', arm=arm)
        with patch.object(semantic_entry, 'diagnostic_plots'), patch.object(semantic_entry, 'write_plots'):
            semantic_entry.main(semantic_args)
        slot = tmp_path/'semantic'/arm/'checkpoints/final.pt'
        calls = []
        def assessment(model, scene, cache, args, out, **kw):
            calls.append((scene.name, kw['scope'], kw.get('actual', False), out.parent.name, kw['layers']))
            result, _ = decode_cached(model, scene, cache,
                [torch.where(ids >= 0, 1, 0) for ids in scene.group_ids], 10., 77)
            assert torch.isfinite(result).all()
            return []
        def args(name, profile=mode):
            flags = [] if profile == 'eight' else ['--'+profile]
            if profile in ('local-response', 'q1-shape-supervision', 'matched-symbol-power'):
                flags = ['--three-tier-scratch', '--attribute-weight', '0.02', '--local-response-weight', '0.1']
                if profile == 'q1-shape-supervision':
                    flags.append('--q1-shape-supervision')
                if profile == 'matched-symbol-power':
                    flags += ['--symbol-power', 'matched', '--through-tier', '2',
                              '--bootstrap-finite-steps', '2', '--render-finite-steps', '2']
            if profile in ('q1-content-gate', 'equal-attribute-weights', 'grouped-latent-supervision'):
                flags.append('--grouped-attribute-supervision')
            if '--grouped-attribute-supervision' in flags:
                flags.append('--three-tier-scratch')
            return entry.parser().parse_args(['--semantic-checkpoint', str(slot), '--out', str(tmp_path/name),
                '--bootstrap-steps', '2', '--render-steps', '2', '--neighbor-steps', '0' if three else '2', '--hidden', '16',
                '--views-per-step', '2', '--validate-every', '2', '--save-every', '1', '--trials', '1',
                '--no-lpips', '--device', 'cpu', '--cpu-threads', '1', '--digital-python', sys.executable]
                + flags)
        with patch.object(entry, 'assess', side_effect=assessment):
            entry.main(args('full'))
            resumed = args('resumed')
            interrupt = 9 if mode == 'matched-symbol-power' else 3 if joint or gated or shaped else 5
            entry.main(resumed, max_updates=interrupt)
            resumed.resume = True
            if mode in ('equal-attribute-weights', 'grouped-latent-supervision'):
                wrong = args('resumed', 'grouped-attribute-supervision')
                wrong.resume = True
                with pytest.raises(ValueError, match='same semantic checkpoint and experiment settings'):
                    entry.main(wrong)
            entry.main(resumed)
        a = torch.load(tmp_path/'full/checkpoints/latest.pt', weights_only=True)
        b = torch.load(tmp_path/'resumed/checkpoints/latest.pt', weights_only=True)
        for key in a['state']:
            torch.testing.assert_close(a['state'][key], b['state'][key], atol=0, rtol=0)
        expected = {'eight': 34, 'three-tier-scratch': 12, 'three-tier-joint': 4,
                    'grouped-attribute-supervision': 12, 'equal-attribute-weights': 12,
                    'grouped-latent-supervision': 12, 'q1-content-gate': 4, 'local-response': 12,
                    'q1-shape-supervision': 4, 'matched-symbol-power': 16}
        assert a['progress'] == b['progress'] and a['progress']['step'] == expected[mode]
        if mode == 'local-response':
            rows = [json.loads(line) for line in (tmp_path/'full/metrics/loss.jsonl').read_text().splitlines()]
            for row in rows:
                auxiliary = row['latent_loss']+.02*row['attributes_loss']+.1*row['local_response_loss']
                assert row['loss'] == pytest.approx(auxiliary+row.get('render_loss', 0.), rel=1e-5)
                assert row['response_latent_grad_norm'] > 0 and row['baseline_latent_grad_norm'] > 0
        assert not any(name == 'drjohnson' and scope == 'validation' for name, scope, _, _, _ in calls)
        assert any(name == 'drjohnson' and actual for name, _, actual, _, _ in calls)
        if joint:
            assert ('truck', 'validation', False, 'joint_bootstrap_00002', [1, 2, 3]) in calls
            assert ('truck', 'validation', False, 'joint_render', [1, 2, 3]) in calls
            def views(run):
                path = tmp_path/run/'metrics/loss.jsonl'
                result = {}
                for row in map(json.loads, path.read_text().splitlines()):
                    tier_metrics = row.get('tier_metrics', {str(row['layer']): row})
                    result.update({(row['phase'], row['phase_step'], tier): item['views']
                                   for tier, item in tier_metrics.items()})
                return result
            with patch.object(entry, 'assess', side_effect=assessment):
                entry.main(args('frozen', 'three-tier-scratch'))
            assert views('full') == views('frozen')
            summary = json.loads((tmp_path/'full/review_summary.json').read_text())
            assert summary['training_mode'] == 'joint_prefix_mean'
        elif gated:
            assert all(layers == [1] for _, _, _, _, layers in calls)
            assert a['state']['encoders.0.gate.readout.weight'].abs().sum() > 0
            assert json.loads((tmp_path/'full/complete.json').read_text())['rates'] == [0, 8]
            with patch.object(entry, 'assess', side_effect=assessment):
                entry.main(args('ungated', 'grouped-attribute-supervision'), max_updates=1)
            # The identity gate preserves the first q1 update's data, noise and loss.
            gated_first, ungated_first = (json.loads((tmp_path/run/'metrics/loss.jsonl').read_text().splitlines()[0])
                                          for run in ('full', 'ungated'))
            assert gated_first['views'] == ungated_first['views']
            assert gated_first['loss'] == ungated_first['loss']
        elif shaped:
            assert all(layers == [1] for _, _, _, _, layers in calls)
            weights = json.loads((tmp_path/'full/shape_calibration.json').read_text())
            assert all(weights[phase]['weight'] > 0 for phase in ('bootstrap', 'render'))
            for line in (tmp_path/'full/metrics/loss.jsonl').read_text().splitlines():
                row = json.loads(line)
                assert row.get('visible_footprint_loss', row.get('shape_render_mse')) > 0
        elif mode == 'matched-symbol-power':
            assert a['plan']['trained_rates'] == [0, 8, 24]
            assert ('truck', 'validation', False, 'layer_02', [1, 2]) in calls
            assert ('drjohnson', 'test', True, 'final', [1, 2]) in calls
            rows = list(map(json.loads, (tmp_path/'full/metrics/loss.jsonl').read_text().splitlines()))
            assert [r['path'] for r in rows] == (['awgn']*2 + ['finite_noiseless']*2)*4
        elif three:
            assert ('truck', 'validation', False, 'layer_02_bootstrap_00002', [2]) in calls
            assert ('truck', 'validation', False, 'layer_03', [2, 3]) in calls
        if a['plan'].get('attribute_supervision'):
            rows = [json.loads(line) for line in (tmp_path/'full/metrics/loss.jsonl').read_text().splitlines()]
            for row in rows:
                weights = dict.fromkeys(FIELDS, 0.25) if mode == 'equal-attribute-weights' else WEIGHTS[row['layer']]
                attrs = sum(weights[k] * row[k+'_loss'] for k in FIELDS)
                auxiliary = row['latent_loss'] + .01*attrs if mode == 'grouped-latent-supervision' else attrs
                assert row['loss'] == pytest.approx(auxiliary + row.get('render_loss', 0.), rel=1e-6)
                if row['phase'] == 'render':
                    assert row['aux_loss'] == pytest.approx(auxiliary, rel=1e-6)
            assert json.loads((tmp_path/'full/complete.json').read_text())['attribute_supervision'] == (
                a['plan']['attribute_supervision']['mode'])
        assert (tmp_path/'full/review.tar.gz').exists()


@pytest.mark.parametrize('failed,rates,layer', [(False, EIGHT_RATES, 1), (True, EIGHT_RATES, 1),
                                               (False, THREE_RATES, 3), (True, THREE_RATES, 3)])
def test_evaluation_received_files_and_failed_cost(tmp_path, failed, rates, layer):
    import hashlib
    import shutil
    from comparison_baselines.digital_link import LinkConfig, file_channel_cost
    from gaussian_jscc import progressive_attribute_evaluation as evaluation
    model, geometry, f, y, active = fixture(rates=rates)
    raw = to_raw(f[active], geometry, model)
    ids = torch.arange(16).reshape(2, 8).masked_fill(~active, -1)
    views = cameras('', split='train')[:2]
    scene = SimpleNamespace(name='tiny', geometry=geometry, groups=[f], group_ids=[ids],
        raw=raw, test_cameras=views, degree=3, white_background=False, reference=Reference(raw))
    args = entry.parser().parse_args(['--out', str(tmp_path), '--device', 'cpu',
                                     '--digital-device', 'cpu', '--trials', '1', '--record-symbol-diagnostics']
                                     + (['--three-tier-scratch', '--grouped-attribute-supervision'] if rates == THREE_RATES else []))
    calls = []
    def execute(python, module, arguments, log):
        assert module == 'comparison_baselines.digital_link'
        params = {str(arguments[i]): arguments[i+1] for i in range(1, len(arguments), 2)}
        src, dst, report = [Path(params[k]) for k in ('--source', '--destination', '--report')]
        cfg = LinkConfig(**{k: (str(params['--'+k.replace('_', '-')]) if k == 'device'
            else int(params['--'+k.replace('_', '-')])) for k in LinkConfig.__dataclass_fields__})
        lost = failed and src.name == 'metadata.bin'
        if not lost:
            shutil.copyfile(src, dst)
        result = dict(status='failed' if lost else 'success', config=vars(cfg),
            source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), snr_db=float(params['--snr-db']),
            seed=int(params['--seed']), noiseless=False, **file_channel_cost(src.stat().st_size, cfg))
        report.write_text(json.dumps(result)); calls.append(src.name)
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render), \
         patch.object(evaluation, '_execute', side_effect=execute):
        rows = evaluation.assess(model, scene, [torch.cat((f, y), -1)], args,
            tmp_path/'evaluation/final/tiny', scope='test', layers=[layer], actual=True)
    assert calls == ['xyz.bin', 'metadata.bin', 'scales.bin']
    row = next(r for r in rows if r['path'] == 'awgn')
    assert row['attribute_errors']['points'] == int(active.sum())
    assert set(row['attribute_errors']['mse']) == set(FIELDS)
    assert 'symbols' not in row['diagnostics']
    clean_row = next(r for r in rows if r['path'] == 'finite_noiseless')
    stats = clean_row['diagnostics']['symbols']
    assert stats['points'] == int(active.sum())
    assert len(stats['mean_power_by_symbol']) == rates[layer]
    assert sum(stats['mean_power_by_symbol'])/rates[layer] == pytest.approx(
        clean_row['diagnostics']['transmitted_power'], rel=1e-6)
    assert sum(stats['centered_power_by_symbol']) == pytest.approx(sum(stats['real_covariance_eigenvalues']))
    assert 1 <= stats['real_covariance_effective_rank'] <= min(rates[layer]*2, stats['points']-1) + 1e-8
    delivered = row['actual_delivery']
    assert delivered['status'] == ('failed' if failed else 'success')
    assert (delivered['metrics'] is None) == failed
    assert delivered['total_channel_uses'] == row['accounting']['total_channel_uses']
    assert row['packet_measured']['payload_complex_symbols'] == int(active.sum())*rates[layer]
    assert row['accounting']['side_channel_uses'] == sum(v['total_channel_uses'] for v in delivered['streams'].values())
    entry.write_review(tmp_path)
    report = json.loads((tmp_path/'review_summary.json').read_text())
    assert report['actual_delivery'][0]['success_rate'] == (0 if failed else 1)
    assert not list(tmp_path.rglob('received.npy'))
    assert not list(tmp_path.rglob('xyz.bin'))
