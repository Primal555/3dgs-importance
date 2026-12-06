from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import THREE_RATES
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_noise_decomposition import ViewMoments, scene_report, verify_archive
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_progressive_attribute_channel import fixture
from test_semantic_attribute_controls import cameras, synthetic_render


def test_unbiased_variance_and_signed_bias_over_limited_samples():
    photo = torch.zeros(3, 1, 1)
    stats = ViewMoments(photo, photo+1, photo+2)
    for offset in (-1, 1):
        stats.add(photo+offset)
    result = stats.summarize()
    assert result['conditional_variance'] == 2.
    assert result['mean_to_photo_mse_corrected'] == -1.
    assert result['mean_to_finite_mse_corrected'] == 0.
    assert result['mean_to_clean_mse_corrected'] == 3.
    assert result['awgn_to_photo_mse'] == 1.
    assert result['photo_cross_term'] == -2.
    assert (result['awgn_to_photo_mse'] == result['awgn_to_finite_mse']
            + result['finite_photo_mse'] + result['photo_cross_term'])


def test_fixed_code_matches_progressive_test_entry_for_every_camera_and_seed():
    torch.manual_seed(34)
    torch.set_num_threads(1)
    model, geometry, features, latent, active = fixture(PRIVATE_ONLY, THREE_RATES)
    model.eval().requires_grad_(False)
    ids = torch.arange(active.numel()).reshape_as(active).masked_fill(~active, -1)
    scene = SimpleNamespace(geometry=geometry, groups=[features], group_ids=[ids],
                            raw=to_raw(features[active], geometry, model), name='tiny',
                            degree=3, white_background=False, test_cameras=cameras('tiny'))
    settings = SimpleNamespace(seed=42, snr=10.)
    seeds = [1042, 1043, 1044]
    with patch('gaussian_jscc.progressive_noise_decomposition.render', side_effect=synthetic_render):
        report = scene_report(model, scene, settings, seeds)
    cached = [torch.cat((features, latent), -1)]
    layout = [3*active.long()]

    def expected_views(seed, **options):
        raw, _ = decode_cached(model, scene, cached, layout, 10., seed, **options)
        views = []
        for cam in scene.test_cameras:
            im = synthetic_render(raw, cam)
            err = (im-cam.original_image[:3]).square().mean()
            views.append(dict(view=cam.image_name, photo_psnr=float(-10*err.log10())))
        return views

    archive = dict(clean={'views': expected_views(1042, clean=True)}, rows=[
        dict(layer=3, path='finite_noiseless', seed=1042, views=expected_views(1042, noiseless=True)),
        *[dict(layer=3, path='awgn', seed=s, views=expected_views(s)) for s in seeds]])
    assert len(verify_archive(report, archive)) == 1 + len(seeds)
    assert report['view_means']['conditional_variance'] > 0
    archive['rows'][1]['views'][0]['photo_psnr'] += 1
    with pytest.raises(ValueError, match='differs from archive'):
        verify_archive(report, archive)
