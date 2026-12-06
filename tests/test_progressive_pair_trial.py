import copy
import json
from types import SimpleNamespace

import torch

from gaussian_jscc import progressive_pair_trial as trial
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import THREE_RATES, state_digest
from gaussian_jscc.progressive_pair_channel import make_pair_codec
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY, fit_loss_scales
from test_progressive_attribute_channel import fixture
from test_semantic_attribute_controls import cameras, Reference, synthetic_render


def test_common_noise_three_arm_bootstrap_render_and_resume(tmp_path, monkeypatch):
    torch.manual_seed(26)
    torch.set_num_threads(1)
    base, geom, features, _, active = fixture(PRIVATE_ONLY, THREE_RATES)
    raw = to_raw(features[active], geom, base)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    settings = SimpleNamespace(views_per_step=2, seed=42, snr=10., grouped_attribute_supervision=False,
                               attribute_weight=.02, ssim_weight=1/3, latent_weight=1., local_response_weight=.1)
    parent = dict(semantic_slot={'checkpoint':'test'}, local_response={'teacher_state_sha256':state_digest(base.semantic.state_dict())},
                  selected_scenes=[dict(name='tiny',role='train')], attribute_supervision={'scales':fit_loss_scales([raw])})
    def scene_loader(*args, **kwargs):
        windows = cameras('tiny', split='train')
        return SimpleNamespace(geometry=geom, name='tiny', groups=[features], group_ids=[ids], raw=raw,
                               degree=3, white_background=False, reference=Reference(raw), cameras=windows,
                               record=dict(blocks_per_batch=2, train_view_names=[c.image_name for c in windows]))
    monkeypatch.setattr(trial, 'endpoint_scene', scene_loader)
    monkeypatch.setattr(trial, 'load_semantic_slot', lambda path: (copy.deepcopy(base.semantic), None))
    monkeypatch.setattr('gaussian_jscc.rendering.render', synthetic_render)
    args = SimpleNamespace(bootstrap_steps=1, render_steps=1, resume=False)
    modes = {m: make_pair_codec(base, m, 42) for m in trial.MODES}
    trial.train(args, tmp_path, parent, settings, modes, {}, torch.device('cpu'))
    recorded = {m: state_digest(model.state_dict()) for m, model in modes.items()}
    controls = json.loads((tmp_path/'execution_checks.json').read_text())
    assert all(controls[m]['status']=='passed' for m in trial.MODES)
    assert len((tmp_path/'loss.jsonl').read_text().splitlines()) == 2
    (tmp_path/'checkpoints/latest.pt').write_bytes((tmp_path/'checkpoints/bootstrap_end.pt').read_bytes())
    args.resume = True
    modes = {m: make_pair_codec(base, m, 42) for m in trial.MODES}
    trial.train(args, tmp_path, parent, settings, modes, {}, torch.device('cpu'))
    assert {m: state_digest(model.state_dict()) for m, model in modes.items()} == recorded
