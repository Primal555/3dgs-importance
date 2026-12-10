from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.geometry_jscc import GeometryResidualCodec, frame, make_delivery, read_base, recover
from gaussian_jscc.geometry_jscc_experiment import compare
from gaussian_jscc.modular_experiment import json_write
from gaussian_jscc.progressive_attribute_channel import (
    LayerConfig,
    LayeredAttributeCodec,
    THREE_RATES,
    state_digest,
)
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_progressive_attribute_channel import fixture


def test_geometry_packet_retains_splats_and_normalizes_actual_transmitted_energy(tmp_path):
    old, geom, f, latent, valid = fixture(PRIVATE_ONLY, THREE_RATES)
    torch.manual_seed(7)
    model = LayeredAttributeCodec(
        old.semantic,
        LayerConfig(
            rates=THREE_RATES,
            hidden=16,
            neighbor_hidden=8,
            neighbors=3,
            attribute_context=True,
            wire_repair=True,
        ),
    ).eval()
    model.set_scene_geometry(geom)
    tier = torch.where(valid, torch.arange(valid.numel()).reshape_as(valid) % 3, 0)
    q = tier[valid]
    ids = torch.where(valid, torch.arange(valid.numel()).reshape_as(valid), -1)
    scene = SimpleNamespace(geometry=geom, groups=[f], group_ids=[ids])
    grid = (f[..., :3][valid] * 65535).round().int().numpy()
    grid[1:3] = grid[1]  # coincident splats still occupy separate packet slots
    codec = GeometryResidualCodec(2).eval()
    digest = state_digest(codec.state_dict())
    models = {digest: codec}
    data = frame(grid, q, 13, symbols=2, model_id=digest)
    noisy = make_delivery(data, grid, q, models, 10.0, 99, False)
    finite = make_delivery(data, grid, q, models, 10.0, 99, True)
    assert len(noisy.received) == 2 * int((q > 0).sum())
    assert np.mean((finite.received**2).sum(1)) == pytest.approx(1.0, abs=1e-6)
    assert not np.array_equal(finite.received, noisy.received)
    folder = tmp_path / 'hybrid'
    inputs = [torch.cat((f, latent), -1)]
    measured, cost = export_packet(model, scene, inputs, [tier], 10.0, 410, folder, geometry_delivery=noisy)
    assert measured['payload_complex_symbols'] == len(noisy.received) + int(
        torch.tensor(THREE_RATES)[q].sum()
    )
    assert cost['total_channel_uses'] == measured['payload_complex_symbols'] + cost['side_channel_uses']
    with pytest.raises(ValueError):
        receive_packet(model, folder)
    with pytest.raises(ValueError):
        receive_packet(model, folder, geometry_models={})
    got = receive_packet(model, folder, geometry_models=models)
    base, fine = recover(data, q, noisy.received, models, 'cpu')
    assert torch.equal(got[:, :3], geom.denormalize(fine[q > 0]))
    direct = frame(grid, q, 13)
    digital = make_delivery(direct, grid, q, {}, 10.0, 99, False)
    export_packet(model, scene, inputs, [tier], 10.0, 410, tmp_path / 'coarse', geometry_delivery=digital)
    control = receive_packet(model, tmp_path / 'coarse', geometry_models={})
    assert torch.equal(control[:, :3], geom.denormalize(base[q > 0]))
    assert torch.equal(got[:, 3:], control[:, 3:])
    assert (folder / 'received.npy').read_bytes() == (tmp_path / 'coarse' / 'received.npy').read_bytes()
    with pytest.raises(ValueError):
        recover(data, q, noisy.received[:-1], models, 'cpu')


def test_partial_digital_precision_handles_holes_and_grid_extremes():
    grid = np.random.default_rng(1).integers(0, 65536, (711, 3), dtype=np.int32)
    grid[:3] = [[65535, 0, 32767], [4, 3, 2], [4, 3, 2]]
    q = torch.arange(len(grid)) % 4
    centers, radii, _, k, _ = read_base(frame(grid, q, 13, promoted=2000), q)
    assert set(radii[q > 0].flatten().tolist()) == {1.5, 3.5}
    assert k == 0 and (centers[q == 0] == 0).all()
    assert ((centers[q > 0] - torch.from_numpy(grid)[q > 0]).abs() <= radii[q > 0]).all()
    full, *_ = read_base(frame(grid, q, 16), q)
    assert torch.equal(full[q > 0], torch.from_numpy(grid)[q > 0].float())


def test_failed_delivery_is_billed_and_excluded_from_physical_quality(tmp_path):
    for arm, cost in [('d16', 120), ('d14', 100)]:
        for trial in (0, 1):
            folder = tmp_path / 'test' / 'truck' / 'q2' / arm / 'awgn' / str(trial)
            folder.mkdir(parents=True)
            success = arm == 'd16' or trial == 0
            json_write(
                folder / 'result.json',
                dict(
                    scene='truck',
                    layout='q2',
                    arm=arm,
                    finite=False,
                    trial=trial,
                    total_uses=cost,
                    geometry_uses=cost - 50,
                    photo_psnr=28.0 + trial,
                    source_psnr=30.0 + trial,
                    delivery=dict(status='success' if success else 'failure'),
                ),
            )
    row = compare(tmp_path, 'test')['d14']['cohorts'][0]
    assert row['total_billed_channel_uses'] == 200
    assert row['success_rate'] == 0.5 and row['paired_successes'] == 1
    assert row['physical_side_delivery'] and row['psnr_given_success']['photo_psnr'] == 28.0
    assert row['photo_psnr'] == 0.0
