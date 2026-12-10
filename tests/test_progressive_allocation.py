import json
import sys
from argparse import Namespace
from dataclasses import replace

import pytest
import torch

from gaussian_jscc import progressive_allocation as entry
from gaussian_jscc import progressive_allocation_codec as backend
from gaussian_jscc.budgeted_allocation_state import load_checkpoint
from gaussian_jscc.modular_experiment import json_write
from gaussian_jscc.position_delivery import MORTON_XYZ
from gaussian_jscc.progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, THREE_RATES
from gaussian_jscc.progressive_attribute_evaluation import assess, decode_cached
from gaussian_jscc.progressive_attribute_experiment import cache_scene
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from gaussian_jscc.transport import decode_metadata
from test_progressive_attribute_joint import copy_sides
from test_semantic_attribute_controls import build_fixture, cameras, model_data


def render(raw, camera, degree, white_background=False, existence=None, colors=None):
    weight = torch.ones_like(raw[:, :1]) if existence is None else existence[:, None]
    color = colors if colors is not None else raw[:, 11:14] + .1*raw[:, 4:7] + .05*raw[:, :3]
    rgb = (color*weight).sum(0).div(17).sigmoid() + camera.bias
    return rgb[:, None, None].expand_as(camera.original_image)


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    torch.manual_seed(73)
    torch.set_num_threads(1)
    monkeypatch.setattr('gaussian_jscc.rendering.render', render)
    monkeypatch.setattr('gaussian_jscc.rendering.load_cameras', cameras)
    monkeypatch.setattr('gaussian_jscc.progressive_attribute_evaluation.transmit_sides', copy_sides)
    run, _ = build_fixture(tmp_path)
    original = entry.read(run/'training.json')
    semantic, *_ = model_data(PRIVATE_ONLY)
    native = LayeredAttributeCodec(semantic, LayerConfig(rates=THREE_RATES, hidden=16, neighbors=3,
                                                       neighbor_hidden=8, neighbor_mixed_only=True))
    native.neighbor_enabled.fill_(True)
    native.eval().requires_grad_(False)
    settings = dict(seed=42, trials=1, snr=10., digital_device='cpu', digital_python=sys.executable)
    plan = dict(semantic_slot=dict(arm=PRIVATE_ONLY, config=semantic.cfg.to_dict()),
                selected_scenes=original['selected_scenes'], scene_records=original['scene_records'],
                clean_photo_supervision=dict(weight=1., target='original training photo'),
                render_weights=dict(ssim_weight=1/3), channel=native.layer_config.to_dict(),
                cost_protocol=backend.PROTOCOL, evaluation=settings)
    family = 'progressive_attribute_alternating_v1'
    (run/'checkpoints').mkdir()
    torch.save(dict(plan=plan, family=family, state=native.state_dict(), progress=dict(step=4400)),
               run/'checkpoints/final.pt')
    json_write(run/'complete.json', dict(codec_id=native.identity(), version=family, step=4400, status='complete'))
    spec = plan['selected_scenes'][0]
    scene = entry.engine.make_scene(spec, *entry.engine.read_ply(spec['ply']), native,
                                    Namespace(**original['settings']), tmp_path/'reference', old=plan['scene_records']['truck'])
    opts = Namespace(**settings, grouped_attribute_supervision=False)
    assess(native, scene, cache_scene(native, scene)['batches'], opts, run/'evaluation/final/truck',
           scope='test', layers=(1, 2, 3, 'mixed'), paths=('awgn',))
    model = backend.AllocationCodec(semantic, native.layer_config)
    model.load_state_dict(native.state_dict())
    model.eval().requires_grad_(False)
    model.set_scene_geometry(scene.geometry)
    return run, scene, model


def test_packet_billing_and_sparse_training_renderer(endpoint, tmp_path):
    _, scene, model = endpoint
    original = torch.arange(len(scene.raw)) % 4
    assert not torch.equal(scene.order, torch.arange(len(original)))
    maps = [original, original*0]
    sparse = original.clone()
    ids = scene.group_ids[0]
    sparse[ids[ids >= 0]] = 0
    sparse[scene.order[-1]] = 2
    maps.append(sparse)
    for i, allocation in enumerate(maps):
        layouts = backend.layout_from_table(scene, allocation)
        cached = backend.cache_layout(model, scene, layouts)
        expected, _ = decode_cached(model, scene, cached, layouts, 10., 1042)
        gated = entry.teacher_raw(model, scene, layouts, 10., 1042, with_gates=True)
        folder = tmp_path/f'packet_{i}'
        measured, accounting = export_packet(model, scene, cached, layouts, 10., 1042, folder)
        _, packet_q = decode_metadata((folder/'metadata.bin').read_bytes())
        assert torch.equal(packet_q, allocation[scene.order])
        meter = backend.ProgressiveCost(model, scene, model.identity(), 10., None)
        cost = meter.details(allocation)
        assert entry.measured_bytes(cost) == measured
        assert cost['total_channel_uses'] == accounting['total_channel_uses']
        received = receive_packet(model, folder)
        torch.testing.assert_close(received, expected, rtol=0, atol=0)
        channel = entry.branch_scene(gated)
        clean = entry.branch_scene(gated, clean=True)
        torch.testing.assert_close(channel[channel[:, -1] > 0, :-1], received, rtol=0, atol=0)
        clean_native, _ = decode_cached(model, scene, cached, layouts, 10., 1042, clean=True)
        torch.testing.assert_close(clean[clean[:, -1] > 0, :-1], clean_native, rtol=0, atol=0)
        cam = scene.test_cameras[0]
        torch.testing.assert_close(render(received, cam, 3), render(channel[:, :-1], cam, 3, existence=channel[:, -1]))


def test_frozen_endpoint_accepts_both_xyz_wire_formats(endpoint, tmp_path):
    _, scene, model = endpoint
    model.cfg = model.semantic.cfg = replace(model.cfg, position_compression='delta_zlib', position_compression_level=6)
    identity = model.identity()
    allocation = torch.arange(len(scene.raw)) % 4
    layouts = backend.layout_from_table(scene, allocation)
    cached = backend.cache_layout(model, scene, layouts)
    legacy = tmp_path/'legacy'
    updated = tmp_path/'updated'
    export_packet(model, scene, cached, layouts, 10., 1042, legacy)
    model.wire_position_cfg = replace(model.cfg, position_compression=MORTON_XYZ)
    measured, cost = export_packet(model, scene, cached, layouts, 10., 1042, updated)
    metered = backend.ProgressiveCost(model, scene, identity, 10., None).details(allocation)
    assert entry.measured_bytes(metered) == measured
    assert metered['total_channel_uses'] == cost['total_channel_uses']
    assert model.identity() == identity
    assert (updated/'xyz.bin').read_bytes().startswith(b'XZ16')
    del model.wire_position_cfg
    assert (updated/'received.npy').read_bytes() == (legacy/'received.npy').read_bytes()
    assert torch.equal(receive_packet(model, legacy), receive_packet(model, updated))


def test_teacher_updates_resumes_and_scores_actual_map(endpoint, tmp_path):
    run, scene, model = endpoint
    out = tmp_path/'teacher'
    args = entry.parser().parse_args(['--run', str(run), '--out', str(out), '--scene', 'truck', '--beta', '.5',
        '--device', 'cpu', '--cpu-threads', '1', '--window-views', '2', '--calibration-views', '1',
        '--test-views', '2', '--trials', '1', '--allocation-steps', '2', '--validate-every', '1',
        '--save-every', '1', '--finite-samples', '4', '--no-lpips'])
    assert entry.main(args, max_updates=1)['status'] == 'interrupted'
    args.resume = True
    result = entry.main(args)
    assert result['status'] == 'complete' and result['frozen_codec_verified']
    assert result['codec_id'] == model.identity() and result['actual_delivery']['success_rate'] == 1.
    initial = load_checkpoint(out/'checkpoints/initial/state.pt')
    final = load_checkpoint(out/'checkpoints/latest/state.pt')
    assert not torch.equal(initial['table']['logits'], final['table']['logits'])
    assert all(torch.equal(value, final['state_dict'][k]) for k,value in model.state_dict().items())
    training = entry.read(out/'training.json')
    assert training['calibration_view_names'] == scene.record['validation_view_names']
    assert training['allocation_train_view_names'] == scene.record['train_view_names']
    checks = entry.read(out/'alignment.json')
    ref = training['objective_reference']
    assert ref['c_ref'] == checks['baselines']['3']['total_channel_uses']
    assert ref['lambda_s'] == 1/3 and ref['mse_ref'] == pytest.approx(ref['q3_source_mse']+ref['q3_clean_photo_mse'])
    assert ref['d_ref'] == pytest.approx(ref['mse_ref']+ref['lambda_s']*ref['structure_ref'])
    evaluations = [json.loads(row) for row in (out/'metrics/validation.jsonl').read_text().splitlines()]
    for row in evaluations:
        rgb = row['source_mse']+row['clean_photo_mse']
        assert row['allocation_distortion'] == pytest.approx(rgb+row['lambda_s']*row['source_structure_error'])
        assert row['rd_score'] == pytest.approx(row['allocation_distortion']/ref['d_ref']+.5*row['total_channel_uses']/ref['c_ref'])
        if row['event'] in ('selected', 'latest', 'uniform_q2', 'uniform_q3'):
            assert row['actual_delivery']['channel_uses_per_attempt'] == row['total_channel_uses']
            assert row['actual_delivery']['photo_psnr_given_success'] == pytest.approx(row['photo_psnr'])


def test_clean_photo_gradient_and_paired_rerenders_for_keep_and_positive_actions(endpoint):
    _, scene, model = endpoint
    cam = scene.cameras[0]
    obj = entry.CleanPhotoDistortion('mse_ssim', 1/3, 1.)
    task = entry.CleanPhotoRenderTask([cam], scene.reference, 3, False, distortion=obj)
    q = torch.arange(len(scene.raw)) % 4
    def decode(q):
        return entry.teacher_raw(model, scene, backend.layout_from_table(scene, q), 10., 1042, with_gates=True)
    def components(rows):
        received, clean = [entry.branch_scene(rows, clean=value) for value in (False, True)]
        image, direct = [render(x[:, :-1], cam, 3, existence=x[:, -1]) for x in (received, clean)]
        rgb, structure = obj.components(image, scene.reference.get(cam, torch.device('cpu')))
        photo = (direct.double()-cam.original_image[:3].double()).square().mean()
        return torch.stack((rgb+photo, structure)), photo
    actual = decode(q).requires_grad_()
    value, grad = task.component_gradient(actual)
    base, clean_error = components(actual)
    assert value == pytest.approx(float(obj.combine(base).detach()))
    direct_grad, = torch.autograd.grad(obj.combine(base), actual)
    torch.testing.assert_close(grad, direct_grad, atol=1e-7, rtol=1e-5)
    for row, tier in [(1, 3), (0, 1), (2, 0)]:
        alt = q.clone()
        alt[row] = tier
        alternative = decode(alt)
        changed, photo = components(alternative)
        if q[row] and tier:
            torch.testing.assert_close(photo, clean_error, rtol=0, atol=0)
        else:
            assert abs(float((photo-clean_error).detach())) > 1e-12
        torch.testing.assert_close(task.delta_components(alternative), changed-base, atol=1e-12, rtol=1e-6)
