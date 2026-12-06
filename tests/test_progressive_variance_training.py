import copy
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc.data import to_raw
from gaussian_jscc.perceptual_objective import PerceptualImageObjective
from gaussian_jscc.progressive_attribute_channel import THREE_RATES, configure_stage, frozen_digest, state_digest
from gaussian_jscc.progressive_attribute_experiment import batch_objective, cache_scene
from gaussian_jscc.progressive_q3_finite_anchor import q3_gradient
from gaussian_jscc.progressive_variance_training import ARMS, pair_step, train
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY, fit_loss_scales
from test_progressive_attribute_channel import fixture
from test_semantic_attribute_controls import cameras, Reference, synthetic_render


def build():
    torch.manual_seed(34)
    torch.set_num_threads(1)
    model, geometry, features, _, active = fixture(PRIVATE_ONLY, THREE_RATES)
    configure_stage(model, 3, 1e-5)
    raw = to_raw(features[active], geometry, model)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    cams = cameras('tiny')
    scene = SimpleNamespace(geometry=geometry, groups=[features], group_ids=[ids], raw=raw, name='tiny',
                            degree=3, white_background=False, reference=Reference(raw), cameras=cams)
    settings = SimpleNamespace(seed=42, snr=10., ssim_weight=1/3, latent_weight=1.,
                               attribute_weight=.02, local_response_weight=.1)
    parent = dict(attribute_supervision={'scales':fit_loss_scales([raw])}, selected_scenes=[
        dict(name='tiny',role='train')], semantic_slot={'checkpoint':'tiny'},
        local_response={'teacher_state_sha256':state_digest(model.semantic.state_dict())})
    return model, scene, settings, parent


@pytest.mark.parametrize('weight', [0., 4.])
def test_paired_gradient_and_loss_match_two_full_differentiable_branches(weight):
    model, scene, settings, parent = build()
    data = cache_scene(model, scene, local_response=True)['training_batches']
    raw_batch = data[0]
    q = 3*(scene.group_ids[0]>=0).long()
    cams = scene.cameras
    centers = torch.stack([c.camera_center for c in cams])
    objective = PerceptualImageObjective('mse_ssim', settings.ssim_weight, 'cpu')
    original = copy.deepcopy(model)
    torch.manual_seed(91)
    branches = [batch_objective(original, scene, raw_batch, q, cams, parent['attribute_supervision']['scales'],
                                settings, response_centers=centers, response_seed=42+900001) for _ in range(2)]
    raw_a, aux_a, _ = branches[0]
    raw_b, aux_b, _ = branches[1]
    assert not torch.equal(raw_a, raw_b)
    expected_rng = torch.get_rng_state()
    coupled = []
    for c in cams:
        a = synthetic_render(raw_a, c)
        b = synthetic_render(raw_b, c)
        ref = scene.reference.get(c, 'cpu')
        coupled.append(.5*(objective(a,ref)[0]+objective(b,ref)[0]+weight*(a-b).square().mean()))
    expected = torch.stack(coupled).mean()+.5*(aux_a+aux_b)
    expected.backward()
    torch.manual_seed(91)
    with patch('gaussian_jscc.progressive_variance_training.render', side_effect=synthetic_render):
        got, metrics = pair_step(model, scene, data, cams, parent, settings, 1, weight)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert got == pytest.approx(float(expected.detach()), abs=1e-6)
    assert got == pytest.approx(metrics['base_loss']+weight*metrics['pair_variance'], abs=1e-6)
    assert metrics['pair_variance'] > 0
    torch.testing.assert_close(q3_gradient(model), q3_gradient(original), rtol=2e-5, atol=1e-7)
    assert all(p.grad is None for name,p in model.named_parameters()
               if not name.startswith(('encoders.2.', 'decoders.2.')))


def test_restart_after_first_paired_update_reproduces_weights_and_calibration(tmp_path):
    base, scene, settings, parent = build()
    history = [dict(scene='tiny',views=[str(c.image_name) for c in scene.cameras],reference_update=i)
               for i in [51,52,53]]
    plan = dict(lr=1e-5, gradient_ratio=.25)
    models = lambda: {k:copy.deepcopy(base) for k in ARMS}
    def endpoint(*args, **kwargs):
        return copy.deepcopy(scene)
    def start(out, stop, resume):
        out.mkdir(exist_ok=True)
        ms = models()
        args = SimpleNamespace(through_step=stop, resume=resume)
        assert train(args,out,parent,settings,ms,plan,history,torch.device('cpu')) == (stop or len(history))
        return ms
    with patch('gaussian_jscc.progressive_variance_training.endpoint_scene',side_effect=endpoint), \
         patch('gaussian_jscc.progressive_variance_training.load_semantic_slot',
               side_effect=lambda *a:(copy.deepcopy(base.semantic),{})), \
         patch('gaussian_jscc.progressive_variance_training.render',side_effect=synthetic_render):
        expected = start(tmp_path/'full',None,False)
        start(tmp_path/'resume',1,False)
        actual = start(tmp_path/'resume',None,True)
    for arm in ARMS:
        assert frozen_digest(actual[arm]) == frozen_digest(base)
        assert state_digest(actual[arm].state_dict()) == state_digest(expected[arm].state_dict())
    assert actual['control'].identity() != actual['variance'].identity()
    assert (tmp_path/'full/calibration.json').read_bytes() == (tmp_path/'resume/calibration.json').read_bytes()
    lines = [json.loads(x) for x in (tmp_path/'resume/loss.jsonl').read_text().splitlines()]
    assert [r['step'] for r in lines] == [1,2,3]
    assert lines[0]['arms']['control']['base_loss'] == lines[0]['arms']['variance']['base_loss']
