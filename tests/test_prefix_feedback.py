import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.context_alternation import select_parameters
from gaussian_jscc.data import to_raw
from gaussian_jscc.prefix_feedback import RATIO, Visit, extend, schedule, step_gradients
from gaussian_jscc.prefix_feedback_experiment import (SCENES, evaluate_scene, fork_refinement,
                                                      optimizer, prepare_plan, save, windows)
from gaussian_jscc.prefix_feedback_runtime import MIB, measure
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_spatial_content import activate, content
from test_wire_prefix_repair import pair


def test_cycle():
    plan = schedule()
    assert Counter(v.lane for v in plan) == {'joint': 1800, 'q1': 561, 'q2': 561, 'q3': 561}
    for scene in range(3):
        for finite, n in [(False, 125), (True, 25)]:
            v = [x for x in plan if x.scene == scene and x.finite == finite and x.lane == 'joint']
            assert Counter(x.layout for x in v) == {1: n, 2: n, 3: n, 'mixed': n}
            assert all(x.upper == 3 for x in v if x.cap == 2)
            assert all(not x.upper for x in v if x.cap == 3)
            assert abs(sum(1 if x.upper == 2 else -1 for x in v if x.cap == 1)) == 1
    for v in plan:
        if v.upper:
            q = torch.tensor([0, 1, 2]).clamp_max(v.cap)
            ext = extend(q, v.cap, v.upper)
            assert torch.equal(ext.clamp_max(v.cap), q)


def test_profile_remembers_peak_before_coverage(monkeypatch):
    rt = SimpleNamespace(model=torch.nn.Linear(1, 1), device=torch.device('cpu'))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 4*MIB)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (24*MIB, 24*MIB))
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: 0)
    rows, size = measure(rt, 'mixed', [4, 8], lambda n: (torch.ones(1), n*3), reserve=2)
    assert size == 4 and [row['peak_mib'] for row in rows] == [12, 24]
    assert [row['valid'] for row in rows] == [True, False]


@pytest.mark.parametrize('lane,layout,cap,high', [
    ('joint', 1, 1, 2), ('joint', 1, 1, 3), ('joint', 2, 2, 3), ('joint', 'mixed', 3, 0),
    ('q1', 'mixed', 1, 3), ('q2', 'mixed', 2, 3), ('q3', 3, 3, 0)])
@pytest.mark.parametrize('finite', [True, False])
def test_gradient_ownership_and_batching(content, lane, layout, cap, high, finite):
    base, geom, f, _ = content
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split'))
    model.set_scene_geometry(geom)
    activate(model)
    batches = [f, f[:1], f.flip(1)]
    raw = to_raw(torch.cat(batches).flatten(0, 1), geom, model)
    cams = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(geometry=geom, groups=batches,
        group_ids=[torch.arange(a.shape[0]*a.shape[1]).reshape(a.shape[:2]) for a in batches],
        raw=raw, cameras=cams, reference=Reference(raw), degree=3, white_background=False)
    teacher = deepcopy(model.semantic).requires_grad_(False).eval()
    cache = entry.cache_scene(model, scene, local_response=True)
    cache['resident_batches'] = cache['training_batches']
    scales = entry.fit_loss_scales([raw])
    args = SimpleNamespace(seed=42, snr=10., attribute_weight=.02, latent_weight=1.,
                           local_response_weight=.1, ssim_weight=1/3, surface_consistency=True)
    v = Visit(lane, layout, finite, cap, high, 0)
    cal = {str(i): dict(surface_weight=.1, weight=.04*i) for i in range(1, 4)}

    def compute(n, feedback):
        torch.manual_seed(268)
        sizes = dict.fromkeys(['clean', 'q1', 'q2', 'q3', 'h12', 'h13', 'h23', 'mixed'], n)
        with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
            loss, stats = step_gradients(model, teacher, scene, cache, cams, args, scales, cal, v, 2, sizes, feedback)
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        assert all(g.isfinite().all() for g in grads.values())
        assert not any(k.startswith('semantic.semantic_encoder.') for k in grads)
        return torch.get_rng_state(), grads, loss, stats

    ref, modified, merged = compute(1, False), compute(1, True), compute(2, True)
    assert torch.equal(ref[0], modified[0]) and torch.equal(modified[0], merged[0])
    assert ref[2] == modified[2] and ref[2] == pytest.approx(merged[2], abs=2e-6)
    assert modified[1].keys() == merged[1].keys()
    for key, grad in merged[1].items():
        torch.testing.assert_close(grad, modified[1][key], atol=2e-6, rtol=2e-5)
    if high:
        assert modified[3]['feedback']['actual_ratio'] == pytest.approx(RATIO, abs=1e-6)
        for key, grad in modified[1].items():
            if key.startswith('semantic.'):
                assert torch.equal(grad, ref[1][key])
            else:
                assert key.startswith(tuple(f'{k}.{cap-1}.' for k in
                                      ('encoders','decoders','wire_repair.layers','attribute_context')))
        assert any(not torch.equal(grad, modified[1][k]) for k, grad in ref[1].items() if k.startswith('encoders.'))
    else:
        assert 'feedback' not in modified[3]
        assert all(torch.equal(g, ref[1][k]) for k, g in modified[1].items())


@pytest.mark.parametrize('lo,hi', [(1,2), (1,3), (2,3)])
def test_high_observation_and_gradient(content, lo, hi):
    base, geom, f, _ = content
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split'))
    model.set_scene_geometry(geom)
    select_parameters(model, f'q{lo}', lo)
    active = torch.ones(f.shape[:2], dtype=torch.bool)
    y = model.semantic.encode(f, active).detach()
    rng = torch.get_rng_state()
    cut = model.prefix_widths[lo]
    parts = (1,)*(len(f))
    low = model.forward_cached(f, y, active.long()*lo, 10., render_chunks=parts)[2]
    end = torch.get_rng_state()
    torch.set_rng_state(rng)
    high = model.forward_cached(f, y, active.long()*hi, 10., render_chunks=parts, prefix_feedback=True)[2]
    assert torch.equal(end, torch.get_rng_state())
    for k in ('received', 'transmitted', 'restored'):
        torch.testing.assert_close(high[k][..., :cut], low[k])
    assert 'wire_loss' not in high
    # 只取新增段的码字损失，排除接收端捷径，检查发送端模拟前缀的可导性。
    high['transmitted'][..., cut:].sum().backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.decoders[lo-1].parameters())
    assert all(p.grad is None for p in model.encoders[hi-1].parameters())


def test_observation_gradients_match_ungrouped_mixed(content):
    model, geom, f, q = content
    select_parameters(model, 'joint', 'mixed')
    y = model.semantic.encode(f,q>0)
    seed = torch.get_rng_state()
    full = model.forward_cached(f, y, q, 10.)[2]
    end = torch.get_rng_state()
    torch.set_rng_state(seed)
    replay = model.forward_cached(f, y, q, 10., render_chunks=(len(q),))[2]
    assert torch.equal(end, torch.get_rng_state())
    torch.testing.assert_close(full['restored'], replay['restored'])
    torch.testing.assert_close(full['wire_losses'], replay['wire_losses'])


def test_paired_validation_and_checkpoint(content, tmp_path):
    model, geom, f, _ = content
    names = cameras('fixture', split='train')
    raw = to_raw(f.flatten(0, 1), geom, model)
    scene = SimpleNamespace(geometry=geom, name='truck', groups=[f],
        group_ids=[torch.arange(f.shape[0]*f.shape[1]).reshape(f.shape[:2])],
        raw=raw, cameras=names, val_cameras=names[:2], reference=Reference(raw), degree=3, white_background=False)
    args = SimpleNamespace(seed=42, views_per_step=2, render_lr=1.e-5, trials=4, snr=10.)
    scenes = dict.fromkeys(SCENES[:3],scene)
    assert list(windows(scenes, schedule(), args)) == list(windows(scenes, schedule(), args))
    cache = entry.cache_scene(model, scene, local_response=True)
    rt = SimpleNamespace(out=tmp_path, device=f.device, settings=args, model=model, load=lambda name: (scene, cache))
    with patch('gaussian_jscc.prefix_feedback_experiment.render',side_effect=synthetic_render):
        evaluate_scene(rt,'truck',dict(eval1=2,eval2=2,eval3=1),'start','validation')
    result = json.loads((tmp_path/'evaluation/start/truck/summary.json').read_text())
    assert len(result['rows']) == 21
    assert all(len(r['per_view_source_photo']) == 2 for r in result['rows'])
    (tmp_path/'checkpoints').mkdir()
    opt = optimizer(model,'joint',args)
    save(rt,{'source_step':57366},72,opt,'joint')
    restored = torch.load(tmp_path/'checkpoints/latest.pt',weights_only=True)
    assert restored['step'] == 72
    opt.load_state_dict(restored['optimizer'])


def test_fork_ordinary_joint_for_feedback(content, tmp_path):
    model, _, f, _ = content
    visits = schedule()
    scene = SimpleNamespace(name='truck', cameras=cameras('fixture', split='train'))
    rt = SimpleNamespace(device=f.device, model=model, scenes=dict.fromkeys(SCENES[:3], scene),
        settings=SimpleNamespace(seed=42, views_per_step=2), hash='base', limit=1., cal={},
        source=dict(total_updates=57366, channel={}, semantic_slot={}))
    ids = list(windows(rt.scenes, visits, rt.settings))
    plan = prepare_plan(rt, 'control', visits, ids, {'q1': 2})
    path = tmp_path/'joint.pt'
    identity = model.identity()
    torch.save(dict(plan=plan, state=model.state_dict(), step=1800, lane='joint'), path)
    with torch.no_grad():
        next(model.encoders[0].parameters()).add_(1.)
    rng = torch.get_rng_state()
    with patch('gaussian_jscc.conditional_delivery_experiment.verify_noise', return_value={}):
        lineage = fork_refinement(rt, path, identity, visits, ids)
        assert rt.model.identity() == identity and torch.equal(torch.get_rng_state(), rng)
        assert lineage['feedback_start'] == 1801 and lineage['refinement_updates'] == 1683
        with pytest.raises(ValueError, match='权重'):
            fork_refinement(rt, path, 'wrong', visits, ids)
        with pytest.raises(ValueError, match='轮换'):
            fork_refinement(rt, path, identity, visits, [[]]+ids[1:])
