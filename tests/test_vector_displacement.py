"""整组复信号的功率、收发边界、梯度及分阶段评估。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.center_detail import detail_wave, unpack_details
from gaussian_jscc.data import Geometry
from gaussian_jscc.displacement_cooperation import tree_index
from gaussian_jscc.displacement_evaluation import snapshot
from gaussian_jscc.displacement_experiment import (check_identity, install, resume, save, update,
                                                   vector_optimizer, write)
from gaussian_jscc.geometry_rounds import detail_waves, unpack_rounds
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.sibling_position_channel import analyze
from gaussian_jscc.vector_displacement import VectorDisplacement, budget


@pytest.fixture
def sample():
    torch.manual_seed(117)
    counts = np.array([31, 16, 63, 1, 13, 249, 77])
    p = SimpleNamespace(points=np.random.default_rng(6).random((counts.sum(), 3)), counts=counts,
                        gains=torch.ones(len(counts), 3))
    scene = SimpleNamespace(geom=Geometry([-8., -4., -6.], [12., 10., 14.], 16))
    spec = SimpleNamespace(snr=7.25, draw=23000)
    model = OnlineGeometry().eval().requires_grad_(False)
    return scene, p, spec, model, VectorDisplacement(model)


def inputs(p):
    return [torch.tensor(x, dtype=torch.float32) for x in analyze(p.points, p.counts)[:8]]


def test_group_budget_and_tail(sample):
    scene, p, spec, model, codec = sample
    assert [budget(n) for n in (2, 4, 8)] == [12, 39, 93]
    for block in codec.sender.maps.values():
        torch.nn.init.normal_(block.mix.weight, std=.07)
    wave = codec.transmit(inputs(p)[:3], p.counts, scene.geom.span, spec.snr)
    slots = tree_index(p.counts, 'cpu')[0]
    energy = torch.cat([sum(t.square().sum((1, 2)) for t in levels) for levels in zip(*wave)])
    summed = energy[slots].masked_fill(slots < 0, 0).sum(1)
    expected = torch.tensor([{1: 0, 2: 12, 4: 39, 8: 93}[n] for n in
                             ((slots >= 0).sum(1)+1).tolist()], dtype=torch.float32)
    assert set(expected.tolist()) == {0, 12, 39, 93}
    torch.testing.assert_close(summed, expected)
    report = codec.energy_report()
    assert report['leaf_uses'] == expected.sum() == sum(v.numel()//2 for r in wave for v in r)
    assert report['power'] == pytest.approx(1., abs=2.e-6)
    assert max(report['round_power'])-min(report['round_power']) > .01


def test_all_slots_change_and_noise_matches(sample):
    scene, p, spec, model, codec = sample
    for head in codec.sender.maps.values():
        torch.nn.init.normal_(head.mix.weight, std=.08)
    values = inputs(p)
    first, second, third = codec.transmit(values[:3], p.counts, scene.geom.span, spec.snr)
    original = VectorDisplacement(model)
    ref_first, *ref_extra = original.transmit(values[:3], p.counts, scene.geom.span, spec.snr)
    assert original.energy_report()['projection_rms'] == 0.
    args = model.net, model.ranges, values, p.counts, spec.snr, spec.draw
    base = detail_wave(*args)
    actual = detail_wave(*args, vector_first=first)
    auxargs = model.net, model.heads, values, p.counts, spec.snr, spec.draw+123, (1,)*8
    aux = unpack_rounds(detail_waves(*auxargs), p.counts, (1,)*8)
    new = unpack_rounds(detail_waves(*auxargs, vector_extra=(second, third)), p.counts, (1,)*8)
    for before, after in zip(unpack_details(base, p.counts), unpack_details(actual, p.counts)):
        j = before[0]
        assert torch.equal(before[2], after[2])
        if j < 3:
            torch.testing.assert_close(before[3]-ref_first[j], after[3]-first[j], atol=8e-7, rtol=0.)
            initial = torch.cat((ref_extra[0][j], ref_extra[1][j]), -1)
            changed = torch.cat((second[j], third[j]), -1)
            torch.testing.assert_close(aux[j]-initial, new[j]-changed, atol=8e-7, rtol=0.)
            assert all(not torch.equal(a, b) for a, b in
                       zip((before[3], *aux[j].chunk(2, -1)), (after[3], *new[j].chunk(2, -1))))
        else:
            assert torch.equal(before[3], after[3]) and torch.equal(aux[j], new[j])


def test_cross_node_gradient_both_endpoints(sample):
    scene, p, _, _, codec = sample
    span = scene.geom.span
    for endpoint in (codec.sender, codec.receiver):
        torch.nn.init.normal_(endpoint.maps['8'].mix.weight, std=.09)
        ts = inputs(p)[:3]
        wave = [torch.randn(len(x), 3, k, requires_grad=True) for x, k in zip(ts, (8, 10, 10))]
        scales = [torch.ones_like(t)*5. for t in ts]
        result = endpoint(wave, scales, p.counts, span, 8.25, ts if endpoint is codec.sender else None)
        # 第一个叶节点的首个实数输出可以读取同组最粗位移的最后一个 Q 分量。
        grad = torch.autograd.grad(result[0][0, 0, 0], wave[2])[0]
        assert grad[0, 2, -1] != 0
        assert not grad[1:].any()


def test_training_snapshot_and_frozen_base(sample, tmp_path):
    scene, p, spec, model, codec = sample
    original = update(model, scene, spec, p, None)
    check_identity({'base': original, 'vector': update(model, scene, spec, p, codec)})
    optimizer = vector_optimizer(codec, 2.e-4, 1.e-5)
    first = update(model, scene, spec, p, codec, optimizer)
    assert first['sender_grad'] > 0 and first['receiver_grad'] > 0
    assert all(any(t.grad is not None and t.grad.norm() > 0 for t in group.parameters())
               for group in (codec.features, codec.embeddings))
    install(model, None)
    assert all(t.grad is None for t in model.parameters())
    assert update(model, scene, spec, p, None) == original
    plan = dict(steps=2, render_every=1, source_sha256='parent', version='vector_displacement_v1')
    write(tmp_path/'plan.json', plan)
    for name in ('training.jsonl', 'validation.jsonl'):
        (tmp_path/name).write_bytes(b'')
    save(tmp_path, plan, {'vector':codec}, {'vector':optimizer}, 1)
    step, arms = snapshot(tmp_path/'step_000001.pt', 'parent', 'cpu', model)
    assert step == 1
    row = update(model, scene, spec, p, arms['vector'])
    assert row['vector']['projection_rms'] > 0 and row['uses'] == original['uses']
    assert update(model, scene, spec, p, codec) == row
    other = VectorDisplacement(model)
    opt2 = vector_optimizer(other, 2.e-4, 1.e-5)
    resume(tmp_path, plan, {'vector': other}, {'vector': opt2})
    assert update(model, scene, spec, p, other, opt2) == update(model, scene, spec, p, codec, optimizer)
