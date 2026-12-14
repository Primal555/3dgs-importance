"""真实 q2 前缀、两份增益和带噪坐标的接口测试。"""
import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.cooperative_link_evaluation import cross, paired_deltas, same_prefix, summary
from gaussian_jscc.cooperative_pair_evaluation import comparisons
from gaussian_jscc.data import Geometry
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_scene import BLOCK, packet
from gaussian_jscc.online_geometry_training import Visit
from gaussian_jscc.progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, THREE_RATES
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_semantic_attribute_controls import model_data, raw_points


def build():
    torch.manual_seed(17)
    sem = model_data(PRIVATE_ONLY)[0]
    sem.cfg.block_size = BLOCK
    raw = raw_points(count=BLOCK*2+11)
    geom = Geometry.fit(raw[:, :3], 16)
    scene = SimpleNamespace(raw=raw, grid=geom.quantize(raw[:, :3]).numpy(), geom=geom, name='sample', blocks=3)
    cfg = LayerConfig(rates=THREE_RATES, hidden=16, wire_repair=True, attribute_context=True, neighbors=8)
    a = LayeredAttributeCodec(sem, cfg)
    b = LayeredAttributeCodec(copy.deepcopy(sem), replace(cfg, cooperative_through=2))
    missing, extra = b.load_state_dict(a.state_dict(), strict=False)
    assert not extra and missing and all('.cooperation.' in k for k in missing)
    with torch.no_grad():
        b.encoders[1].requires_grad_(False)
        next(b.encoders[1].parameters()).add_(.01)
    return scene, dict(native=a.eval(), cooperative=b.eval())


@torch.no_grad()
def test_real_q2_trajectory_with_gains_and_no_q3():
    torch.set_num_threads(1)
    scene, endpoints = build()
    args = 0, scene.blocks, 123, 10., 2323, 2
    a, b = [packet(scene, m, *args, attributes=True, highest=2) for m in endpoints.values()]
    same_prefix(a, b)
    assert a.received.shape == (len(a.points), 48)
    assert len(a.points) < len(scene.raw) and a.tiers.min() == 1 and a.tiers.max() == 2
    assert not torch.equal(a.received[:, 16:], b.received[:, 16:])
    assert a.gains.shape == (3, 2)
    with pytest.raises(ValueError, match='前缀'):
        same_prefix(a, replace(b, received=-b.received))
    with pytest.raises(ValueError, match='最高档'):
        packet(scene, endpoints['native'], *args, attributes=True, highest=1)
    model = OnlineGeometry().eval().requires_grad_(False)
    vector = VectorDisplacement(model).eval()
    spec = Visit(scene.name, 0, scene.blocks, 123, 2323, 10., ())
    def measure(raw):
        assert torch.isfinite(raw).all()
        return dict(source_psnr=float(raw.square().mean()), photo_psnr=float(raw.mean()))
    row = cross(model, dict(initial=vector, render=copy.deepcopy(vector)), endpoints,
                scene, spec, SimpleNamespace(attribute_batch=2), measure)
    assert row['fields']['gain'] == 12*scene.blocks
    assert row['fields']['attributes'] == int((8*(a.tiers == 1)+24*(a.tiers == 2)).sum())
    assert row['uses'] == sum(row['fields'].values())
    assert summary([row])['sample']['10.0']['photo_psnr']['render']['cooperative_vs_initial'] == 0.


def test_paired_effects():
    def data(exact, actual):
        return {k: dict(source_psnr=v, photo_psnr=v) for k, v in [('full', actual), ('exact_xyz', exact)]}
    paired = paired_deltas(dict(native=dict(initial=data(21, 19)), cooperative=dict(initial=data(24, 20))))
    r = paired['photo_psnr']['initial']
    assert r['exact_xyz'] == 3 and r['full'] == 1 and r['interaction'] == -2
    assert r['native_xyz_loss'] == 2 and r['cooperative_xyz_loss'] == 4


def test_compare_hold_native_and_late_joint():
    def record(value):
        metric = dict(photo_psnr=value, source_psnr=value+1, views=[dict(view='a')])
        return dict(accounting=dict(total_channel_uses=123), codec_id='m',
                    metrics=metric, A_only=metric, B_only=metric)

    common = dict(scope='test', seed=51, tier_sha256='same', pairs=4, tiers=[0, 10, 5])
    row = dict(**common, arms=dict(hold=record(22), native=record(21), cooperative=record(24)))
    previous = dict(**common, arms=dict(hold=record(22), joint=record(23)))
    diff = comparisons(row, previous)
    assert diff['hold']['metrics']['photo_psnr'] == 2
    assert diff['native']['A_only']['source_psnr'] == 3
    assert diff['joint']['B_only']['photo_psnr'] == 1
    with pytest.raises(ValueError, match='噪声'):
        comparisons(row, dict(previous, seed=52))
    previous['arms']['joint']['accounting']['total_channel_uses'] += 1
    with pytest.raises(ValueError, match='成本'):
        comparisons(row, previous)
