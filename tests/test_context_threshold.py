"""训练以实际投递结果为准。单场景推理只使用发送端统计量和预算。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_curve_experiment import make_policy
from gaussian_jscc.context_keep import ContextKeep
from gaussian_jscc.context_threshold import MODES, describe, fit, predict
from gaussian_jscc import context_threshold_experiment as exp
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


def test_predictions_and_interpolation():
    features = torch.tensor([[0., 0.], [1., 0.]])
    distortion = torch.tensor([[[1., .5, 1.], [1., 2., .6]],
                               [[1., .7, 1.], [1., 2., 1.4]]])
    choices = [[.5, .5], [.6, .5], [.8, .9]]
    model = fit(features, [60, 80], choices, distortion)
    for f in features:
        assert predict(model, f, 60, 'shared') == predict(model, f, 80, 'shared')
        assert predict(model, f, 60, 'budget')['index'] == 1
        assert predict(model, f, 80, 'budget')['index'] == 2
        mid = predict(model, f, 70, 'budget')
        assert mid['log_relative_loss'] == pytest.approx(model['shared'].mean(0).tolist())
    assert predict(model, features[0], 80, 'scene')['index'] == 2
    assert predict(model, features[1], 80, 'scene')['index'] == 0
    for p in (40, 100):
        with pytest.raises(ValueError):
            predict(model, features[0], p, 'scene')
    for anchors in ([80, 60], [60, 60]):
        with pytest.raises(ValueError):
            fit(features, anchors, choices, distortion)
    with pytest.raises(ValueError):
        fit(features, [60, 80], choices, distortion*0)
    scaled = fit(features, [60, 80], choices, distortion*torch.tensor([4., 2.])[:, None, None])
    assert torch.allclose(scaled['weights'], model['weights'])


def test_nearest_neighbor_and_training_samples():
    scene = SimpleNamespace(name='truck', blocks=1, raw=torch.zeros(2, 7),
                            record=dict(train_view_names=['a', 'b'], validation_view_names=['c'],
                                        test_view_names=['d']))
    scene.raw[1, 0] = 2.
    data = SimpleNamespace(valid=torch.tensor([[True, True, False]]), points=torch.ones(1, 3, 187),
                           ids=torch.tensor([[[0, 1], [0, 1], [0, 1]]], dtype=torch.int16),
                           edges=torch.tensor([[[0., 1.], [1., 0.], [0., 0.]]], dtype=torch.float16))
    data.points[0, 1, 59:] *= -1
    assert describe(scene, data).tolist() == pytest.approx([.5, 1/3, 0.], abs=1e-6)
    specs = exp.training(scene, 99, 2, 2)
    assert specs[0].draw != specs[1].draw and specs[0].views == specs[1].views
    scene.record['test_view_names'].append('a')
    with pytest.raises(ValueError):
        exp.training(scene, 99, 2, 2)
    data.edges.zero_()
    with pytest.raises(ValueError):
        describe(scene, data)


def identity():
    return dict(endpoint='fixed', coordinate_sha256='c', snapshot_sha256='s', policy_sha256='p',
                gain_sha256='g', gain_mode='learned', snr_db=10., batch=2, cost='measured',
                gaps=[.84, .76], reference='q2', objective='fixed', ply_sha256={k: k for k in exp.TRAIN})


def test_old_search_provides_positions_only(tmp_path):
    plan = identity()
    old = dict(plan, version='context_search_v1', scenes=list(exp.TRAIN), rounds=1)
    del old['gain_sha256'], old['gain_mode']
    exp.write(tmp_path/'plan.json', old)
    for name in exp.TRAIN:
        for key in ('b60', 'b80'):
            folder = tmp_path/name/key
            folder.mkdir(parents=True)
            exp.write(folder/'history.json', [dict(stage='A', round=1, selected=[1., 1.], result=-100)])
    choices, prior = exp.candidates(tmp_path, plan)
    assert choices[:2] == [plan['gaps'], [1., 1.]] and prior['truck']['b80'] == 1
    with pytest.raises(ValueError):
        exp.candidates(tmp_path, dict(plan, policy_sha256='other'))
    with pytest.raises(ValueError):
        exp.compare(plan, dict(plan, gain_sha256='stale'), calibrated=True)


@torch.no_grad()
def test_real_chain_and_frozen_controller(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.arange(len(scene.raw))
    scene.record = dict(train_view_names=['a'], validation_view_names=['b'], test_view_names=['c'])
    attr = endpoints['native'].requires_grad_(False)
    net = ContextKeep().eval()
    cfg = SimpleNamespace(seed=42, validation_views=1, attribute_batch=2)
    model = OnlineGeometry().eval().requires_grad_(False)
    model.vector = VectorDisplacement(model).eval()
    objective = CleanPhotoDistortion('mse_ssim', 1/3, 1.)
    records = dict.fromkeys(exp.TRAIN)
    scene.name = 'truck'
    policy, ref, _ = make_policy(scene, attr, net, cfg, identity())
    assert torch.isfinite(describe(scene, policy.data)).all() and ref > 0

    def stream(*_, **kwargs):
        for name in exp.TRAIN:
            scene.name = name
            yield scene

    def reference(_, spec, *args, **kwargs):
        def render(raw):
            assert torch.isfinite(raw).all()
            return dict(source_psnr=25., photo_psnr=24., source_photo_psnr=26., source_mse=.004,
                        structure_error=.04, photo_mse=.005, views=[dict(name=spec.views[0])])
        return render

    monkeypatch.setattr(exp, 'sources', stream)
    monkeypatch.setattr(exp, 'reference_views', reference)
    monkeypatch.setattr(exp, 'candidates', lambda *_: ([[.84, .76], [1., .9]], {}))
    exp.write(tmp_path/'plan.json', {})
    args = SimpleNamespace(old_search=tmp_path, out=tmp_path/'train', views=1, draws=2, seed=4,
                           manifest=None, root=None, resume=True, percent=[70], scenes=list(exp.TRAIN),
                           split='test', trials=1, curve=None)
    exp.train(args, model, attr, net, records, cfg, objective, identity())
    args.policy = args.out/'policy.pt'
    args.out = tmp_path/'report'
    for _ in range(2):
        exp.assess(args, model, attr, net, records, cfg, objective, identity())
    results = exp.read(args.out/'complete.json')['results']
    for r in results.values():
        assert set(r['b70']) == {'frozen', *MODES}
        assert all(v['uses'] <= r['q2']['uses']*.7 for v in r['b70'].values())
        assert len({v['tier_sha256'] for v in r['b70'].values()}) == 1
