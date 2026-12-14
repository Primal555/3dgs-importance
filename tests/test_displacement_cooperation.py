"""坐标树分组、同噪声交付、双端学习与中断续训。"""
from types import SimpleNamespace

import numpy as np
import torch
import pytest

from gaussian_jscc.center_detail import lengths_for, normalize
from gaussian_jscc.center_link import noise
from gaussian_jscc.data import Geometry
from gaussian_jscc.displacement_cooperation import tree_index, leaf_errors
from gaussian_jscc.displacement_experiment import make_arms, update, save, resume
from gaussian_jscc.geometry_rounds import detail_waves
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_training import write
from gaussian_jscc.sibling_position_channel import analyze, tree_sizes


def sample():
    torch.manual_seed(33)
    model = OnlineGeometry().eval().requires_grad_(False)
    counts = np.array([31, 32, 29, 97, 156, 21])
    packet = SimpleNamespace(counts=counts, gains=torch.ones(len(counts), 3),
                             points=np.random.default_rng(8).random((counts.sum(), 3)))
    scene = SimpleNamespace(geom=Geometry([-8., -4., -6.], [12., 10., 14.], 16))
    spec = SimpleNamespace(snr=7.25, draw=12100)
    return model, packet, scene, spec


def test_group_index_and_center_invariance():
    counts = np.arange(1, 257)
    lengths = tree_sizes(counts)[0]
    slots, owner, pos = tree_index(counts, 'cpu')
    assert (slots[owner, pos] == torch.arange(len(owner))).all()
    np.testing.assert_array_equal((slots >= 0).sum(1), lengths-1)
    for col, end, width in ((0, 4, 2), (4, 6, 4), (6, 7, 8)):
        np.testing.assert_array_equal((slots[:, col:end] >= 0).sum(1), lengths//width)
    shift = torch.repeat_interleave(torch.randn(len(lengths), 3), torch.as_tensor(lengths), dim=0)
    assert leaf_errors(shift, torch.zeros_like(shift), torch.ones(3), counts).max() < 1e-11


def test_wave_identity_power_and_group_isolation():
    model, p, _, spec = sample()
    truth = [torch.tensor(x, dtype=torch.float32) for x in analyze(p.points, p.counts)[:8]]
    assert len(truth[2]) > 1
    arms = make_arms('cpu')
    args = (model.net, model.heads, truth, p.counts, spec.snr, spec.draw, (1,)*8)
    baseline = detail_waves(*args)
    leaves = []
    for j, value in enumerate(truth[:3]):
        sizes = lengths_for(p.counts, j, len(value))
        x, logs = normalize(value, sizes)
        t = model.net[j].to_uniform(x, model.net[j].knots())
        z = model.heads[j].encode(t, 2, model.heads[j].width)
        leaves.append((x, logs, sizes, z[..., 2*model.heads[j].width:][:, :, :2]))
    for name, arm in arms.items():
        for a, b in zip(detail_waves(*args, cooperation=arm), baseline):
            assert torch.equal(a, b)
        torch.nn.init.normal_(arm.sender.head[-1].weight, std=.2)
        coded = arm.transmit(leaves, p.counts, spec.snr)
        sent = detail_waves(*args, cooperation=arm)
        assert torch.equal(baseline[0], sent[0])
        offset = 0
        for j, z in enumerate(coded):
            torch.testing.assert_close(z.norm(dim=2), torch.ones_like(z[..., 0]), atol=2e-6, rtol=0.)
            # 按旧协议的原始张量形状独立重建同一噪声。
            eps = noise(z.new_empty((len(z), 3, 2*model.heads[j].width)), spec.draw+8+j, spec.snr)
            n = len(z)*3
            assert torch.equal(sent[1][offset:offset+n], (z+eps[..., :2]).reshape(-1, 2))
            offset += n
        assert torch.equal(baseline[1][offset:], sent[1][offset:])
        altered = list(leaves)
        x = leaves[0][0].clone()
        x[0] += .2
        altered[0] = (x, *leaves[0][1:])
        changed = arm.transmit(altered, p.counts, spec.snr)
        assert torch.equal(coded[2][1:], changed[2][1:])
        assert torch.equal(coded[2][0], changed[2][0]) == (name == 'point')


def test_match_and_train_both_sides(tmp_path):
    model, p, scene, spec = sample()
    arms = make_arms('cpu')
    opts = {k: torch.optim.AdamW(m.parameters(), lr=.0002) for k, m in arms.items()}
    base = update(model, scene, spec, p, None)
    for k, m in arms.items():
        assert update(model, scene, spec, p, m) == base
        row = update(model, scene, spec, p, m, opts[k])
        assert row['sender_grad'] > 0 and row['receiver_grad'] > 0
        assert row['fields'] == base['fields']
        model.cooperation = None
        assert all(t.grad is None for t in model.parameters())
    plan = dict(steps=2, render_every=1)
    write(tmp_path/'plan.json', plan)
    for file in ('training.jsonl', 'validation.jsonl'):
        (tmp_path/file).write_bytes(b'{}\n')
    save(tmp_path, plan, arms, opts, 1)
    (tmp_path/'training.jsonl').write_bytes(b'{}\n{}\n')
    saved = make_arms('cpu')
    new = {k: torch.optim.AdamW(m.parameters(), lr=.003) for k, m in saved.items()}
    with pytest.raises(ValueError):
        resume(tmp_path, dict(plan, steps=99), saved, new)
    assert resume(tmp_path, plan, saved, new) == 1
    assert (tmp_path/'training.jsonl').read_bytes() == b'{}\n'
    for k, m in saved.items():
        assert update(model, scene, spec, p, m, new[k]) == update(model, scene, spec, p, arms[k], opts[k])


def test_paired_window_log(monkeypatch):
    from gaussian_jscc import displacement_experiment as training
    from gaussian_jscc.online_geometry_training import Visit
    model, p, scene, spec = sample()
    v = Visit('truck', 0, len(p.counts), 30, spec.draw, spec.snr, ())
    monkeypatch.setattr(training, 'packet', lambda *args, **kwargs: p)
    row = training.paired(model, None, scene, v, SimpleNamespace(attribute_batch=8),
                          dict(base=None, **make_arms('cpu')))
    assert row['scene'] == 'truck' and row['points'] == len(p.points)
    assert row['arms']['point'] == row['arms']['base'] == row['arms']['group']
    assert sum(row['fields'].values()) == row['arms']['base']['uses']
    row['arms']['point']['world_rmse'] += 3.e-8
    training.check_identity(row['arms'])
    row['arms']['point']['uses'] += 1
    with pytest.raises(ValueError, match='uses'):
        training.check_identity(row['arms'])
    row['arms']['point']['uses'] -= 1
    row['arms']['group']['leaf_rmse'] *= 1.01
    with pytest.raises(ValueError, match='leaf_rmse'):
        training.check_identity(row['arms'])
