"""验证两组收到相同信号，且只更新各自的位移模型。"""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.data import Geometry
from gaussian_jscc.displacement_evaluation import snapshot
from gaussian_jscc.displacement_experiment import install, resume, save, vector_optimizer, write
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_scene import Packet
from gaussian_jscc.online_geometry_training import Visit
from gaussian_jscc.vector_displacement import VectorDisplacement
from gaussian_jscc.vector_render_experiment import pair_step


class AttributeProbe:
    attr_mean = torch.zeros(11)
    attr_std = torch.ones(11)

    def set_scene_geometry(self, geom):
        self.semantic = self

    def receive(self, z, gains, q, xyz, snr, noise_variance):
        return xyz.square()+z[..., :3], None

    def decode(self, y, live, xyz):
        return torch.cat((xyz, y, y.new_ones((*xyz.shape[:2], 8))), dim=-1)


def test_paired_render(monkeypatch, tmp_path):
    torch.manual_seed(16)
    model = OnlineGeometry().eval().requires_grad_(False)
    model.fine.dense_grid = True
    a = VectorDisplacement(model)
    arms = dict(relative=a, render=copy.deepcopy(a))
    opts = {n: vector_optimizer(m, 2e-5, 1e-6) for n, m in arms.items()}
    counts = np.array([30, 16, 7, 31, 1])
    n = int(counts.sum())
    tiers = torch.randint(1, 4, (n,))
    points = np.random.default_rng(23).random((n, 3))
    p = Packet(points, counts, torch.ones(len(counts), 3), tiers, torch.rand(n, 96),
               int(torch.tensor([0, 8, 24, 48])[tiers].sum()))
    spec = Visit('unit', 0, len(counts), 123, 456, 7.25, ('a', 'b'))
    scene = SimpleNamespace(geom=Geometry([-1., -1., -1.], [3., 4., 5.], 16), degree=0,
                            record=dict(white_background=False))
    config = SimpleNamespace(attribute_batch=2, xyz_weight=.001)
    # 图像只取依赖收到的坐标的属性。若回放梯度遗漏属性，这里会得到零。
    def render(raw, camera, *args):
        return raw[:, 3:6].mean(0)[:, None, None].expand(3, 16, 16)/camera

    monkeypatch.setattr('gaussian_jscc.rendering.render', render)
    views = ({'a': 1, 'b': 2}, SimpleNamespace(get=lambda cam, device: torch.zeros(3, 16, 16)))
    obs = p.received.clone()
    row = pair_step(model, AttributeProbe(), scene, spec, config, views, arms, opts, p)
    assert torch.equal(obs, p.received)
    assert row['uses'] == sum(row['fields'].values()) and row['fields']['attributes'] == p.attribute_uses
    left, right = row['arms'].values()
    assert left['loss'] == right['leaf_loss'] and left['world_rmse'] == right['world_rmse']
    assert right['xyz_image_grad'] > 0
    assert right['loss'] == pytest.approx(right['image_loss'] + .001*right['xyz_loss'])
    assert all(r[k] > 0 for r in (left, right) for k in ('sender_grad', 'receiver_grad'))
    assert any(not torch.equal(x, y) for x, y in zip(a.parameters(), arms['render'].parameters()))
    install(model, None)
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    plan = dict(version='vector_render_v1', source_sha256='parent', render_every=1, steps=2)
    write(tmp_path/'plan.json', plan)
    for name in ('training.jsonl', 'validation.jsonl'):
        (tmp_path/name).touch()
    save(tmp_path, plan, arms, opts, 1)
    assert resume(tmp_path, plan, arms, opts) == 1
    step, restored = snapshot(tmp_path/'step_000001.pt', 'parent', 'cpu', model)
    assert step == 1
    for name in arms:
        for x, y in zip(arms[name].parameters(), restored[name].parameters()):
            assert torch.equal(x, y) and not y.requires_grad
    p.attribute_uses += 1
    with pytest.raises(ValueError, match='计费'):
        pair_step(model, AttributeProbe(), scene, spec, config, views, arms, opts, p)
