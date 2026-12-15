"""分配、坐标与属性交接。只用小场景和真实编解码器，渲染指标由 CPU 替身提供。"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.budgeted_allocation_evaluation import tier_hash
from gaussian_jscc.context_allocation import assess_layout, layouts, read_policy, summarize
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_scene import BLOCK, decoded_scene
from gaussian_jscc.pair_frame import source_order
from gaussian_jscc.progressive_allocation_codec import allocated_packet, allocation_endpoint, checked_tiers
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion
from gaussian_jscc.progressive_attribute_channel import THREE_FAMILY
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


@pytest.fixture
def inputs():
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.random.default_rng(33).permutation(len(scene.raw))
    return scene, endpoints['cooperative']


def test_real_prefix_and_archived_identity(inputs, tmp_path):
    _, attr = inputs
    channel = attr.layer_config.to_dict()
    records = {'sample': dict(validation_view_names=['camera'])}
    plan = dict(version=THREE_FAMILY, channel=channel, scene_records=records,
                schedule=[dict(stage=i, phase='render', steps=100) for i in (1, 2, 3)],
                total_updates=300, settings=dict(snr=10., seed=42, ssim_weight=1/3),
                semantic_slot=dict(arm=attr.semantic.arm, config=attr.cfg.to_dict()))
    ck = tmp_path/'checkpoints/layer_02.pt'
    ck.parent.mkdir()
    torch.save(dict(plan=plan, family=THREE_FAMILY, progress=dict(step=200), state=attr.state_dict()), ck)
    path = tmp_path/'evaluation/layer_02/sample/summary.json'
    path.parent.mkdir(parents=True)
    row = dict(layer=2, codec_id=attr.identity(), path='awgn')
    path.write_text(json.dumps(dict(rows=[row])), encoding='utf8')
    restored, info = allocation_endpoint(ck, records, 'cpu')
    assert restored.identity() == attr.identity() and info['through'] == 2
    for bad in ([0, 2, 3], [-1, 1, 2], [1., 0., 2.], [1, 2]):
        with pytest.raises(ValueError, match='PLY'):
            checked_tiers(bad, 3, info['through'])
    path.write_text(json.dumps(dict(rows=[dict(row, codec_id='other')])), encoding='utf8')
    with pytest.raises(ValueError, match='身份'):
        allocation_endpoint(ck, records, 'cpu')


def test_cost_deltas_follow_original_rows_and_last_donor():
    rng = np.random.default_rng(432)
    n = BLOCK*6+13
    scene = SimpleNamespace(raw=np.empty(n), order=rng.permutation(n))
    q = torch.ones(n, dtype=torch.long)
    q[scene.order[:BLOCK]] = 0
    q[scene.order[BLOCK]] = 3
    q[scene.order[2*BLOCK:4*BLOCK]] = torch.from_numpy(rng.integers(0, 4, 2*BLOCK))
    q[scene.order[-13:-1]] = 0
    rows = scene.order[[0, BLOCK, BLOCK+1, 2*BLOCK, 4*BLOCK, -1]]
    original = AllocationUses(scene, q, 3)
    changes = original.changes(rows)
    assert changes[1, 1] == -40-2*6  # sole q3 in a q1 block
    assert changes[2, 3] == 40      # another q3 already transmits both gains
    for row, predicted in zip(rows, changes):
        for k, delta in enumerate(predicted):
            candidate = q.clone()
            candidate[row] = k
            actual = AllocationUses(scene, candidate, 3).fields
            assert sum(actual.values())-sum(original.fields.values()) == delta
    with pytest.raises(ValueError, match='行号'):
        original.changes([-1])
    assert sum(original.histogram()['q0_to_q3'].values()) == int((q == 0).sum())


def test_archive_replay_checks_original_scene_and_table(tmp_path):
    path = tmp_path/'deployment/selected_tiers.npy'
    path.parent.mkdir()
    scene = SimpleNamespace(name='truck', raw=np.empty(4))
    q = torch.tensor([1, 0, 1, 2])
    np.save(path, q.byte().numpy(), allow_pickle=False)
    (tmp_path/'complete.json').write_text(json.dumps(dict(tier_sha256=tier_hash(q))), encoding='utf8')
    assert torch.equal(read_policy(path, scene, 2), q)
    (tmp_path/'plan.json').write_text(json.dumps(dict(spec=dict(name='other'))), encoding='utf8')
    with pytest.raises(ValueError, match='其他场景'):
        read_policy(path, scene, 2)
    np.save(path, q.flip(0).numpy(), allow_pickle=False)
    with pytest.raises(ValueError, match='摘要'):
        read_policy(path, scene, 2)


@torch.no_grad()
def test_ply_table_preserves_blocks_prefix_noise_and_actual_cost(inputs):
    scene, attr = inputs
    q = torch.zeros(len(scene.raw), dtype=torch.long)
    q[scene.order[:BLOCK]] = 1
    q[scene.order[2*BLOCK:]] = 2
    p, clean = allocated_packet(scene, attr, q, 2, 10., 231, 1, clean=True)
    assert p.counts.tolist() == [BLOCK, 11] and p.gain_counts().tolist() == [1, 2]
    assert p.attribute_uses == BLOCK*8+11*24 and len(clean) == BLOCK+11
    assert (p.received[:BLOCK, 16:] == 0).all()
    assert np.array_equal(p.points, scene.grid[q[scene.order] > 0]/65535.)
    # A missing middle block cannot push later receivers onto new noise samples.
    other = q.clone()
    other[scene.order[BLOCK:2*BLOCK]] = 1
    other[scene.order[0]] = 2
    full, _ = allocated_packet(scene, attr, other, 2, 10., 231, 1)
    torch.testing.assert_close(p.received[-11:], full.received[-11:])
    model = OnlineGeometry().eval()
    model.vector = VectorDisplacement(model).eval()
    p.gains[0, 1] = float('nan')  # untransmitted padding
    rx = model(p.points, p.counts, scene.geom, p.gains, 10., 231, gain_counts=p.gain_counts())
    assert rx.gains[0, 1] == 1 and rx.fields['gain'] == 6*(1+2)
    assert dict(rx.fields, attributes=p.attribute_uses) == AllocationUses(scene, q, 2).fields
    recovered = decoded_scene(attr, p, rx, 1)
    assert torch.isfinite(recovered).all()
    torch.testing.assert_close(recovered, decoded_scene(attr, p, rx, 2), rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_single_remaining_point_and_stress_controls(inputs):
    scene, attr = inputs
    q = torch.zeros(len(scene.raw), dtype=torch.long)
    with pytest.raises(ValueError, match='均为 q0'):
        allocated_packet(scene, attr, q, 2, 10., 231, 2)
    q[4] = 1
    model = OnlineGeometry().eval()
    model.vector = VectorDisplacement(model).eval()
    def metrics(raw):
        assert raw.shape == (1, 59) and torch.isfinite(raw).all()
        return dict(photo_mse=.003, source_mse=.002, structure_error=.006, source_psnr=27., photo_psnr=25.)
    objective = CleanPhotoDistortion('mse_ssim', 1/3, 1.)
    result = assess_layout(model, attr, scene, q, 2, SimpleNamespace(draw=57, snr=10.), 2, metrics, objective)
    assert result['fields']['lower'] == 0 and result['fields']['attributes'] == 8
    assert result['fields']['gain'] == 6 and result['allocation_distortion'] == pytest.approx(.007)
    q[10:110] = 2
    choices = layouts(scene, dict(through=2, seed=42), q.numpy().astype(np.uint8))
    assert 'q3' not in choices
    assert torch.equal(choices['policy_keep_q1'], (q > 0).long())
    shuffled = choices['shuffled_positive']
    assert torch.equal(q > 0, shuffled > 0) and torch.equal(q.bincount(), shuffled.bincount())
    p, _ = allocated_packet(scene, attr, q, 2, 10., 55, 2)
    ids = source_order(q[scene.order].numpy())[0]
    assert torch.equal(p.tiers, q[scene.order[ids]])
    assert np.array_equal(p.points, scene.grid[ids]/65535.)
    rows = {k: result for k in choices}
    data = summarize([rows, rows])
    assert data['deltas']['policy_vs_shuffle']['uses'] == 0
    with pytest.raises(ValueError, match='成本'):
        summarize([rows, dict(rows, policy=dict(result, fields={}))])
