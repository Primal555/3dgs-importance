from dataclasses import make_dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from gaussian_jscc import spatial_error_correlation as audit
from gaussian_jscc.attribute_context_layout import scene_layout
from gaussian_jscc.data import Geometry


@pytest.mark.parametrize('scale', ['block', 'point'])
def test_reorder_preserves_joint_attributes_and_each_row(scale):
    x = torch.arange(4*9*59).reshape(4, 9, 59)
    x[:, :, :3] = x[0, :, :3].clone()
    y = audit.regroup(x, [3, 1, 5], scale, 22)
    assert torch.equal(y, audit.regroup(x, [3, 1, 5], scale, 22))
    assert torch.equal(y[:, :, :3], x[:, :, :3])
    assert not torch.equal(x, y)
    # 按同一列的试次编号排序后，整行各项必须完全复原。
    indices = y[:, :, 3].argsort(0)
    assert torch.equal(y.gather(0, indices[..., None].expand_as(y)), x)
    if scale == 'block':
        for group in indices.split([3, 1, 5], 1):
            assert (group == group[:, :1]).all()
    else:
        assert (indices[:, 0] != indices[:, 1]).any()


def test_bad_retained_counts_are_rejected():
    with pytest.raises(ValueError):
        audit.regroup(torch.zeros(4, 9, 5), [3, 1, 4], 'point', 12)


def test_one_geometry_reception_for_all_noise_draws(monkeypatch):
    draws, decoded = [], []
    rx = make_dataclass('Rx', ['power', 'gains'])(.1, torch.tensor([1., 2.]))
    def draw(attr, seed):
        draws.append(seed)
        return SimpleNamespace(counts=[3, 1], seed=seed)
    def receive(model, attr, scene, tx, seed, fields):
        assert not draws
        return tx.draw(attr, seed), rx
    def decode(attr, packet, received, batch):
        assert received.gains is rx.gains
        assert received.power == (0. if packet is None else .1)
        decoded.append(received.power)
        return torch.zeros(4, 59)
    tx = SimpleNamespace(clean=None, draw=draw)
    monkeypatch.setattr(audit, 'Transmission', lambda *a: tx)
    monkeypatch.setattr(audit, 'receive', receive)
    monkeypatch.setattr(audit, 'decoded_scene', decode)
    monkeypatch.setattr(audit, 'measure', lambda *a: [dict.fromkeys(audit.METRICS, 0.)])
    specs = [SimpleNamespace(draw=i) for i in range(4)]
    config = SimpleNamespace(attribute_batch=1, batch=2, repeats=2)
    audit.check_layout(None, None, None, None, config, config, {}, specs, [])
    assert draws == [0, 1, 2, 3]
    assert decoded == [0., .1, .1, .1, .1]


@pytest.mark.parametrize('tier', [1, 2])
def test_layout_uses_archived_batch_rng_and_ply_order(tier):
    n = 4*audit.BLOCK+17
    original = torch.rand(n, 3, generator=torch.Generator().manual_seed(123))
    order = np.random.default_rng(42).permutation(n)
    geometry = Geometry.fit(original, 16)
    raw = original[order]
    scene = SimpleNamespace(geom=geometry, raw=raw, order=order, record={})
    xyz = geometry.normalize(raw).split(audit.BLOCK)
    groups = [pad_sequence(xyz[i:i+2], batch_first=True) for i in range(0, len(xyz), 2)]
    archived = SimpleNamespace(groups=groups, geometry=geometry,
                               group_ids=[torch.ones(g.shape[:2]) for g in groups])
    expected = scene_layout(archived, tier, 700043)
    q = audit.validation_layout(scene, tier, True, 42, blocks_per_batch=2)
    assert torch.equal(q[order], torch.cat([x.flatten() for x in expected]))
    assert set(q.tolist()) == set(range(tier+1))
    assert (audit.validation_layout(scene, tier, False, 42, blocks_per_batch=2) == tier).all()


def test_measured_mse_is_variance_plus_squared_mean_error():
    x = torch.rand((4, 3, 7, 9), generator=torch.Generator().manual_seed(900))
    source, photo = x[0]*.5, x[1]*.25
    row = dict(zip(audit.METRICS, audit.image_moments(x, source, photo)))
    for k, ref in [('source', source), ('photo', photo)]:
        torch.testing.assert_close(row[k+'_mse'], row['variance'] + row['mean_to_'+k+'_mse'])
        mse = (x-ref).square().mean((1, 2, 3))
        torch.testing.assert_close(row[k+'_psnr'], (-10*mse.log10()).mean())


@pytest.mark.parametrize('sign', [-1, 1])
def test_same_point_errors_but_opposite_render_effects(sign):
    # 两个同块高斯的噪声同向或相消。每个点单独的误差在所有分组中相等。
    eps = torch.linspace(-.2, .2, 4)
    samples = torch.stack((eps, eps*sign), 1).unsqueeze(2)
    def score(x):
        img = (.5+x.mean(1)).reshape(-1, 1, 1, 1)
        ref = torch.full_like(img[0], .5)
        return [dict(zip(audit.METRICS, audit.image_moments(img, ref, ref).tolist()))]
    scores = {'natural': [score(samples)]}
    for scale in ('block', 'point'):
        scores[scale] = [score(audit.regroup(samples, [2], scale, i)) for i in range(4)]
    delta = audit.summarize(scores)['change']
    assert abs(delta['block']['source_mse']) < 1.e-8
    assert delta['point']['source_mse']*sign < 0
    assert delta['point']['source_psnr']*sign > 0
