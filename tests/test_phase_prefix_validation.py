import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import phase_prefix_validation as phase
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.data import to_raw
from gaussian_jscc.prefix_feedback_experiment import score
from gaussian_jscc.progressive_attribute_evaluation import decode_cached, layout_for
from test_conditional_delivery import delivery
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_spatial_content import content
from test_wire_prefix_repair import pair


@pytest.fixture
def phase_runtime(delivery, tmp_path):
    _, model, geom, f, _ = delivery
    with torch.no_grad():
        for p in model.delivery_decoder.parameters():
            p.add_(torch.randn_like(p)*.01)
    batches = [f, f.flip(1), f[:1]]
    ids = [torch.arange(x.shape[0]*x.shape[1]).reshape(x.shape[:2]) for x in batches]
    ids[-1][0, -2:] = -1
    raw = to_raw(torch.cat([x[i >= 0] for x, i in zip(batches, ids)]), geom, model)
    scene = SimpleNamespace(geometry=geom, raw=raw, group_ids=ids, reference=Reference(raw),
                            val_cameras=cameras('fixture'), degree=3, white_background=False)
    cache = dict(resident_batches=[torch.cat((masked_batch(model, x, (i >= 0).long()), x), -1)
                                   for x, i in zip(batches, ids)])
    return SimpleNamespace(model=model, device=torch.device('cpu'), out=tmp_path,
                           settings=SimpleNamespace(seed=42, trials=4, snr=10.),
                           load=lambda name: (scene, cache))


@pytest.mark.parametrize('groups', [1, 2, 3])
def test_shared_prefix_matches_all_independent_paths(phase_runtime, groups):
    rt, model = phase_runtime, phase_runtime.model
    model.spatial_eval_groups = groups
    with phase._validation(rt, 'truck') as (scene, data, layouts):
        with patch.object(model, 'encode', wraps=model.encode) as encode, \
                patch.object(model, 'receive', wraps=model.receive) as receive:
            raw, diagnostics, actual = phase._decode(rt, scene, data, layouts, groups)
        assert encode.call_count == len(actual)
        assert receive.call_count == 5*len(actual)
        assert sum(actual) == len(data) and max(actual) == groups
        assert len(raw) == 10
        for key, result in raw.items():
            tier, path, _, seed = key
            labels = layout_for(scene, tier, 700043, layers=3)
            expected, diag = decode_cached(model, scene, data, labels, 10., seed,
                                           noiseless=path == 'finite_noiseless')
            assert torch.equal(result, expected), key
            assert diagnostics[key] == pytest.approx(diag, rel=1.e-6, abs=1.e-9)


def test_phase_profile_and_scene_preserve_training(phase_runtime):
    rt, model = phase_runtime, phase_runtime.model
    model.train()
    model.decoders[0].eval()
    model.active_stage = (1, 2, 3)
    before = model.identity(), [m.training for m in model.modules()]
    state = torch.get_rng_state()
    groups = phase.profile_validation(rt)
    profile = json.loads((rt.out/'profile_phase.json').read_text(encoding='utf8'))
    assert profile['selected'] == groups
    assert len(profile['timings']) >= 2
    assert all(t['valid'] for t in profile['timings'])
    with patch('gaussian_jscc.prefix_feedback_experiment.render', side_effect=synthetic_render):
        result = phase.evaluate_phase(rt, 'truck', groups)
        assert torch.equal(state, torch.get_rng_state())
        assert before == (model.identity(), [m.training for m in model.modules()])
        assert model.active_stage == (1, 2, 3) and not hasattr(model, 'spatial_eval_groups')
        assert result['codec_id'] == before[0] and result['scope'] == 'validation'
        assert result['views'] == ['test_0', 'test_1']
        assert result['seconds'] >= result['decode_seconds'] > 0
        assert result['groups'] == groups and sum(result['merged_batches']) == 3
        expected = [(t, 'finite_noiseless' if i < 0 else 'awgn', max(i, 0), 1042+max(i, 0))
                    for t in (2, 3) for i in range(-1, 4)]
        assert [(r['layer'], r['path'], r['trial'], r['seed']) for r in result['rows']] == expected
        with phase._validation(rt, 'truck') as (scene, data, layouts):
            model.spatial_eval_groups = groups
            raw = decode_cached(model, scene, data, layouts, 10., 1045)[0]
            assert result['rows'][-1]['per_view_source_photo'] == score(
                raw, scene.val_cameras, scene, rt.device)['per_view_source_photo']


def test_validation_error_restores_training(phase_runtime):
    rt, model = phase_runtime, phase_runtime.model
    model.train()
    model.active_stage = 2
    model.spatial_eval_groups = 17
    state = torch.get_rng_state()
    with patch.object(model, 'receive', side_effect=RuntimeError('test error')):
        with pytest.raises(RuntimeError, match='test error'):
            phase.evaluate_phase(rt, 'truck', 2)
    assert model.training and model.wire_repair.training and model.active_stage == 2
    assert model.spatial_eval_groups == 17 and torch.equal(state, torch.get_rng_state())
