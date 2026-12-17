"""验证中心交付的测试集隔离、逐试次配对、点序和邻接诊断。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_allocation import assess_layout
from gaussian_jscc.context_center import CenterTail, estimate, tables
from gaussian_jscc.context_center_diagnostics import center_errors, edge_counts, rates, summarize
from gaussian_jscc.context_center_transfer import check_archive, paired
from gaussian_jscc.context_curve_experiment import specs_for
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_scene import decoded_scene
from gaussian_jscc.pair_frame import source_order
from gaussian_jscc.progressive_allocation_codec import allocated_packet
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


def test_center_outlier_and_cross_tier_loss():
    error = center_errors(torch.tensor([[0., .5, 1.], [0., 2., 3.]])/65535., torch.zeros(2, 3))
    assert error['over_one_fraction'] == .5
    assert error['p999'] >= error['p99'] >= error['p95'] >= error['mean']
    q = torch.tensor([[1, 1, 3, 2]])
    ref = torch.tensor([[[1, 2], [0, 3], [0, 1], [0, 2]]])
    alt = ref.flip(-1).clone()
    alt[0, 0, 0] = 3
    valid = torch.ones_like(ref, dtype=torch.bool)
    counts = edge_counts((ref, valid), (alt, valid), q)
    assert counts.tolist() == [8, 1, 6, 1, 4, 1]
    assert rates(counts)['set_change'] == .25
    assert rates(torch.zeros(6))['cross_tier_change'] is None


def test_holdout_views_and_archive():
    rec = dict(train_view_names=[], validation_view_names=[], test_view_names=['a', 'b'])
    scene = SimpleNamespace(record=rec, name='drjohnson', blocks=16)
    specs = specs_for(scene, 'test', None, 3)
    assert len({s.draw for s in specs}) == 3 and all(s.views == ('a', 'b') for s in specs)
    data = dict(snr_db=10., draw=specs[0].draw, tier_sha256='same', fields={'x': 3},
                measured_uses=3, received=dict(views=[dict(name='a'), dict(name='b')]))
    check_archive(data, specs[0], 'same', {'x': 3})
    for edit in [dict(measured_uses=4), dict(draw=specs[1].draw), dict(tier_sha256='other'),
                 dict(received=dict(views=[dict(name='c'), dict(name='b')]))]:
        with pytest.raises(ValueError):
            check_archive({**data, **edit}, specs[0], 'same', {'x': 3})
    rec['train_view_names'] = ['a']
    with pytest.raises(ValueError):
        specs_for(scene, 'test', None, 3)


@pytest.mark.parametrize('mixed', [False, True])
@torch.no_grad()
def test_actual_delivery_matches_center_swap_and_cross_render(mixed, monkeypatch):
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.name = 'truck'
    scene.record = dict(train_view_names=['a'], validation_view_names=['b'], test_view_names=['c'])
    scene.order = np.arange(len(scene.raw))[::-1].copy()
    spec = specs_for(scene, 'test', None, 3)[0]
    q = torch.arange(len(scene.raw)) % 4 if mixed else torch.full((len(scene.raw),), 3)
    ids = source_order(q[scene.order].numpy())[0]
    attr = endpoints['native']
    model = OnlineGeometry().eval().requires_grad_(False)
    model.fine.dense_grid = True
    model.vector = VectorDisplacement(model).eval()
    net = CenterTail().eval()
    lookup = tables(model.fine)
    seen = []

    def measure(raw):
        seen.append(raw.clone())
        return dict(source_psnr=float(raw[:, 1].mean()), photo_psnr=float(raw[:, 4].mean()),
                    source_mse=.1, structure_error=.02, photo_mse=.03, views=[dict(name='c')])

    reference = assess_layout(model, attr, scene, q, 3, spec, 2, measure, CleanPhotoDistortion('mse_ssim', 1/3, 1.))
    seen.clear()
    cams = [SimpleNamespace(camera_center=torch.tensor([2., 3., 4.]))]
    row = paired(scene, q, spec, model, attr, net, lookup, 2, measure, cams, scene.raw[ids],
                 reference['fields'], reference)
    assert row['fields'] == reference['fields']
    assert row['uses'] == reference['measured_uses']
    assert row['neighbors']['original']['vs_original']['missing'] == 0
    assert bool(row['neighbors']['original']['vs_xyz16']['cross_tier_edges']) == mixed
    assert row['diagnostics']['learned6']['attributes']['points'] == len(ids)
    old, dense, learned, position, context = seen
    assert torch.equal(position[:, :3], learned[:, :3]) and torch.equal(position[:, 3:], old[:, 3:])
    assert torch.equal(context[:, :3], old[:, :3]) and torch.equal(context[:, 3:], learned[:, 3:])
    summary = summarize([row])
    assert summary['scores']['learned6']['source_ssim'] == .98
    assert summary['effects']['photo_psnr']['position'] == 0.
    with pytest.raises(ValueError):
        summarize([row, row])

    # 单独把两种中心接收器接入整链路，核对复用相对位移后的计算结果。
    p, _ = allocated_packet(scene, attr, q, 3, spec.snr, spec.draw, 2)
    for tail, result in [(None, dense), (net, learned)]:
        def upper(points, counts, geom, frame, power, db, seed):
            x, span, coarse, fields = model.coarse_centers(points, counts, geom, frame, power, db, seed)
            center, uses = estimate(model.fine, lookup, tail, x, span, coarse, db, seed, 6)
            return center, dict(**fields, refinement=uses)

        monkeypatch.setattr(model, 'upper', upper)
        rx = model(p.points, p.counts, scene.geom, p.gains, spec.snr, spec.draw, gain_counts=p.gain_counts())
        assert torch.equal(decoded_scene(attr, p, rx, 2), result)
