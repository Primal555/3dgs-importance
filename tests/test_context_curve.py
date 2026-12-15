"""检查实发曲线、相机与独立验证，包括有缺口的近邻。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_curve_experiment import (adjacency, crossings, make_policy, measure_point,
                                                    point_report, specs_for)
from gaussian_jscc.context_keep import ContextKeep
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


def test_crossings_use_actual_uses_and_one_common_layout():
    def pt(cost, a, b):
        return dict(uses=cost, source_psnr=a, photo_psnr=b)
    pts = dict(q2=pt(100, 3, 4), b60=pt(59, 4, 3), b70=pt(69, 2, 4), b90=pt(88, 3, 4))
    result = crossings(pts)['q2']
    assert [result[k]['point'] for k in ('source_psnr', 'photo_psnr', 'both')] == ['b60', 'b70', 'b90']
    assert result['both']['saved_fraction'] == pytest.approx(.12)
    del pts['b90']
    assert crossings(pts)['q2']['both'] is None


def test_neighborhood_includes_missing_and_excludes_padding():
    data = SimpleNamespace(valid=torch.tensor([[True, True, True, False]]),
                           ids=torch.tensor([[[1, 2], [2, 1], [1, 0], [1, 0]]]),
                           edges=torch.tensor([[[1, 1], [1, 0], [1, 1], [0, 0]]]))
    a = adjacency(torch.tensor([[0, 1, 3, 0]]), data)
    assert a['source_neighbor_edges'] == [[0, 1, 0, 1], [0, 0, 0, 1], [0]*4, [1, 1, 0, 0]]
    assert a['source_points_with_neighbor'][1][3] == 1


def test_camera_split_and_real_packets(tmp_path):
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.name, scene.order = 'truck', np.arange(len(scene.raw))
    scene.record = dict(train_view_names=['a'], validation_view_names=['b', 'c'], test_view_names=['d'])
    cfg = SimpleNamespace(seed=42, validation_views=1, attribute_batch=2)
    valid = specs_for(scene, 'validation', cfg, 2)
    test = specs_for(scene, 'test', cfg, 2)
    assert valid[0].views == ('b', 'c') and test[0].views == ('d',)
    assert len(set(s.draw for s in valid+test)) == 4
    scene.record['train_view_names'].append('d')
    with pytest.raises(ValueError):
        specs_for(scene, 'test', cfg, 2)
    attr = endpoints['native'].requires_grad_(False)
    policy, ref, _ = make_policy(scene, attr, ContextKeep().eval(), cfg, dict(batch=3))
    model = OnlineGeometry().eval().requires_grad_(False)
    model.vector = VectorDisplacement(model).eval()
    def measure(raw):
        assert torch.isfinite(raw).all()
        return dict(source_psnr=25., photo_psnr=24., source_photo_psnr=26., source_mse=.004,
                    structure_error=.04, photo_mse=.005, views=[dict(name='d')])
    objective = CleanPhotoDistortion('mse_ssim', 1/3, 1.)
    for p in (40, 90, 140):
        cap = p*ref//100
        layout = policy.allocate((.84, .76), cap)
        args = (tmp_path/str(p), model, attr, scene, layout, cap, ref, test, cfg, objective, measure,
                policy.data)
        row = measure_point(*args)
        assert row == measure_point(*args)
        assert row['attributes']+row['geometry']+row['gain'] == row['uses'] <= cap
    with pytest.raises(ValueError):
        point_report([dict(tier_sha256='h', fields=dict(attributes=1), measured_uses=0)], ref)
