from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_xyz_cross import cross, effects, paired
from gaussian_jscc.context_allocation import assess_layout
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_training import Visit
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


def test_position_context_interaction():
    a, b = torch.randn(3, 59), torch.randn(3, 59)
    x = cross(a, b)
    assert torch.equal(x['position'][:, 3:], a[:, 3:]) and torch.equal(x['context'][:, :3], a[:, :3])
    assert torch.equal(x['context'][:, 3:], b[:, 3:]) and torch.equal(x['position'][:, :3], b[:, :3])
    metrics = ('source_psnr', 'photo_psnr', 'source_mse', 'structure_error')
    scores = {k: dict.fromkeys(metrics, v) for k,v in zip(x, [2., 3., 4., 6.])}
    result = effects([dict(scores=scores)])['source_psnr']
    assert result['interaction'] == 1 and result['total'] == 4
    with pytest.raises(ValueError):
        cross(a, b[:-1])


def test_cross_replays_packed_scene():
    torch.set_num_threads(1)
    scene, endpoints = build()
    attr = endpoints['native']
    scene.order = np.arange(len(scene.raw))
    model = OnlineGeometry().eval().requires_grad_(False)
    model.vector = VectorDisplacement(model).eval()
    spec = Visit('truck', 0, scene.blocks, 0, 102401, 10., ('a',))
    q = torch.arange(len(scene.raw)) % 4
    def measure(raw):
        assert raw.isfinite().all()
        return dict(source_psnr=float(raw[:, 1].mean()), photo_psnr=float(raw[:, 4].mean()),
                    source_mse=.1, structure_error=.02, photo_mse=.03, views=[dict(name='a')])
    row = assess_layout(model, attr, scene, q, 3, spec, 2, measure, CleanPhotoDistortion('mse_ssim', 1/3, 1.))
    args = model, attr, scene, spec, SimpleNamespace(attribute_batch=2), q, measure
    pair = paired(*args, row)
    scores = pair['scores']
    assert len(scores) == 9
    assert scores['received']['photo_psnr'] == scores['position']['photo_psnr']
    assert scores['exact']['source_psnr'] == scores['position']['source_psnr']
    with pytest.raises(ValueError):
        paired(*args, dict(row, draw=888))
