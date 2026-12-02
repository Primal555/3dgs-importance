import math
from types import SimpleNamespace

import torch

from gaussian_jscc import progressive_variance_probe as probe
from gaussian_jscc.progressive_attribute_channel import THREE_RATES
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_progressive_attribute_channel import fixture


@torch.no_grad()
def test_variance_selection_replays_q1_and_pairs_equal_interventions(monkeypatch):
    torch.manual_seed(19)
    torch.set_num_threads(1)
    model, geometry, features, y, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model.eval().requires_grad_(False)
    scene = SimpleNamespace(geometry=geometry, groups=[features], group_ids=[active.long()-1],
                            degree=3, white_background=False, name='small')
    chosen = probe.stratified_blocks(31, 8, 904)
    assert len(set(chosen)) == 8 and all(i*31//8 <= b < (i+1)*31//8 for i, b in enumerate(chosen))
    global_rng = torch.get_rng_state()
    xyz, clean, masks = probe.selection_masks(model, features[:1], y[:1], 10, 5, 800)
    assert torch.equal(torch.get_rng_state(), global_rng)
    raw, noisy = probe.receive_scene(model, scene, [(y, None)], 8, [0], 10, 1042)
    official, _ = decode_cached(model, scene, [torch.cat((features, y), -1)], [active.long()], 10, 1042)
    torch.testing.assert_close(raw, official, rtol=0, atol=0)
    for group, selections in masks.items():
        for mask in selections.values():
            assert mask.sum() == 2
            restored = probe.restore_group(noisy, clean, group, mask)
            affected = torch.zeros_like(restored, dtype=torch.bool)
            lo, hi = probe.GROUPS[group]
            affected[..., lo:hi] = mask[..., None]
            assert torch.equal(restored[affected], clean[affected])
            assert torch.equal(restored[~affected], noisy[~affected])

    def render(attributes, camera, degree, white):
        return attributes[:, 3:6].T.unsqueeze(1).clone()

    monkeypatch.setattr('gaussian_jscc.rendering.render', render)
    photo = render(official, None, 3, False)*0.7
    camera = SimpleNamespace(image_name='view', original_image=photo)
    base_mse = (render(official, camera, 3, False)-photo).square().mean().item()
    base_psnr = -10*math.log10(base_mse)
    result = probe.photo_rows(raw, model, scene, [camera], {'view':{'photo_psnr':base_psnr}},
                              noisy, clean, xyz, masks, torch.arange(8))
    for label, selection in masks['geometry'].items():
        restored = probe.restore_group(noisy, clean, 'geometry', selection)
        recovered = official.clone()
        recovered[:8] = probe.to_raw(model.semantic.decode(restored, active[:1], xyz)[active[:1]], geometry, model)
        mse = (render(recovered, camera, 3, False)-photo).square().mean().item()
        row = result['geometry'][label][0]
        assert abs(row['photo_psnr_gain_db']-(-10*math.log10(mse)-base_psnr)) < 2e-6
