import hashlib
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from gaussian_jscc.pixel_local_renderer import _cpu_render
from gaussian_jscc.sibling_control import LayoutWaveform, control_uses
from gaussian_jscc.sibling_delivery import make_directory, pack_attributes, receive
from gaussian_jscc.sibling_geometry import decode_layout, encode_layout
from gaussian_jscc.sibling_geometry_audit import evaluation_camera, group_center_diagnosis
from gaussian_jscc.sibling_local_positions import LocalProfile, LocalRanges, schedule, wrap_directory
from gaussian_jscc.sibling_position_channel import PositionProfile, RATES, analyze, band_rows
from gaussian_jscc.sibling_render_probe import blend_cpu


def shared():
    base = PositionProfile(np.full((len(RATES), 3), .1), np.full(len(RATES), 2.25))
    return LocalProfile(base, np.full(3, .125), np.full(3, 2.))


def sample():
    rng = np.random.default_rng(43)
    q = rng.integers(1, 4, 521)
    q[256:512] = 0
    layout, ids = encode_layout(q)
    counts, tiers = decode_layout(layout)
    grid = rng.integers(28000, 28200, (len(ids), 3))
    grid[5] = [2000, 4000, 28100]
    return layout, counts, tiers, grid/65535.


@pytest.mark.parametrize('split', [False, True])
def test_local_ranges_decode_physical_burst_and_charge_every_section(split):
    layout, counts, tiers, unit = sample()
    profile = shared()
    bands = analyze(unit, counts)
    ranges = LocalRanges.from_source(bands, counts, split=split)
    assert bool(sum(np.count_nonzero(d) for d in ranges.increments)) == split
    encoded_ranges = ranges.serialize()
    decoded = LocalRanges.parse(encoded_ranges, counts, split)
    for i in range(3):
        bound, flags = decoded.fields(counts, i)
        assert np.all(abs(bands[i]) <= bound + 1e-12)
        np.testing.assert_array_equal(flags, ranges.increments[i] != 0)
    attr = pack_attributes(np.ones((len(unit), 48), np.complex64), tiers)
    cid = hashlib.sha256(b'model').hexdigest()
    base = make_directory(layout, [0, 0, 0, 1, 2, 1], np.ones((len(counts), 3)), cid, profile.base, unit)
    full = sum(3*n*k for n, k in zip(band_rows(counts), RATES)) + sum(np.count_nonzero(x) for x in ranges.increments)
    control_length = control_uses(len(wrap_directory(base, ranges, profile, 0)))
    # Force a non-multiple of three omissions to exercise independent axis slots.
    cap = control_length + full + len(attr) - 7
    keep, uses = schedule(ranges, counts, cap-control_length-len(attr))
    assert sum(np.count_nonzero(~k) for k in keep) == 7
    for k, increments in zip(keep, ranges.increments):
        assert k[increments != 0].all()
    with threadpool_limits(2):
        control = LayoutWaveform()
        head = control.transmit(wrap_directory(base, ranges, profile, cap))
        clean = profile.transmit(bands, counts, ranges, keep, snr=10., seed=12, noiseless=True)
        assert len(clean) == uses
        np.testing.assert_allclose(abs(clean), 1, atol=1e-6)
        wire = np.r_[head, clean, attr]
        assert len(wire) == cap
        got = receive(wire, control, profile, cid)
        assert got.exact_xyz16 and sum(got.uses) == cap
        np.testing.assert_array_equal(got.unit, unit)
        np.testing.assert_array_equal(got.tiers, tiers)
        np.testing.assert_array_equal(pack_attributes(got.attributes, got.tiers), attr)
        noisy = profile.transmit(bands, counts, ranges, keep, snr=10., seed=12, noiseless=False)
        old = profile.base.transmit(bands, counts, snr=10., seed=12, noiseless=False)
        shared_uses = sum(3*n*k for n, k in zip(band_rows(counts)[3:], RATES[3:]))
        np.testing.assert_array_equal(noisy[-shared_uses:], old[-shared_uses:])
        with pytest.raises(ValueError, match='withheld'):
            receive(np.r_[head, noisy, attr], control, profile, cid)
        with pytest.raises(ValueError, match='length'):
            receive(wire[:-1], control, profile, cid)
        with pytest.raises(ValueError, match='profile'):
            receive(wire, control, profile.base, cid)
    with pytest.raises(ValueError, match='budget'):
        schedule(ranges, counts, 0)
    with pytest.raises(ValueError, match='range section'):
        LocalRanges.parse(encoded_ranges + b'trailing', counts, split)
    damaged = bytearray(zlib.decompress(encoded_ranges))
    damaged[0] = 17
    with pytest.raises(ValueError, match='exponent'):
        LocalRanges.parse(zlib.compress(damaged), counts, split)


@pytest.mark.parametrize('live', [0, 1])
def test_no_fine_nodes_have_no_per_pair_symbols(live):
    counts = np.array([0, live, 0])
    unit = np.full((live, 3), 93./65535)
    bands = analyze(unit, counts)
    r = LocalRanges.from_source(bands, counts, split=True)
    r = LocalRanges.parse(r.serialize(), counts, True)
    k, n = schedule(r, counts, 10000)
    profile = shared()
    w = profile.transmit(bands, counts, r, k, snr=10, seed=8, noiseless=True)
    assert len(w) == n == 36 * live
    np.testing.assert_array_equal(np.rint(profile.receive(w, counts, r, k)*65535), np.rint(unit*65535))


def test_resized_photo_drives_raster_dimensions_and_principal_point():
    colmap = SimpleNamespace(width=1957, height=1092, model='PINHOLE', params=[1500, 1400, 978., 546.])
    pose = SimpleNamespace(qvec2rotmat=lambda: np.eye(3), tvec=np.zeros(3))
    camera = evaluation_camera(colmap, pose, (979, 546), 2, 'truck.jpg')
    assert (camera.image_width, camera.image_height) == (490, 273)
    np.testing.assert_allclose(camera.principal, [244.5, 136.])
    np.testing.assert_allclose(camera.focal, [1500*490/1957, 1400*273/1092], rtol=1e-6)
    colmap.params = [1500, 1400, 960., 538.]
    shifted = evaluation_camera(colmap, pose, (1957, 1092), 2, 'full.jpg')
    xyz = torch.tensor([.02, .18, 2., 1.])
    clip = xyz @ shifted.full_proj_transform
    pixel = ((clip[:2]/clip[3]+1)*torch.tensor([shifted.image_width, shifted.image_height])-1)*.5
    np.testing.assert_allclose(shifted.focal * xyz.numpy()[:2]/2 + shifted.principal, pixel, atol=5e-5)


def test_group_center_substitution_separates_motion_of_the_group_from_motion_within_it():
    camera = SimpleNamespace(image_width=100, image_height=100, rotation=np.eye(3), translation=np.zeros(3),
                             focal=np.array([100., 100.]), principal=np.array([50., 50.]))
    original = np.full((8, 3), .5)
    original[:, :2] = 0.
    got = original.copy()
    got[:, 0] += .03
    got[::2, 1] += .001
    got[1::2, 1] -= .001
    row = group_center_diagnosis(original, got, np.array([8]), np.array([0., 0., 0., 1., 1., 1.]), {'x': camera})
    assert row['perfect_group_centers']['over_one_pixel_or_behind'] == 0
    assert row['perfect_within_groups']['over_one_pixel_or_behind'] == 1
    assert row['perfect_group_centers']['world_rmse'] == pytest.approx(.001)
    assert row['perfect_within_groups']['world_rmse'] == pytest.approx(.03)


@pytest.mark.parametrize('white', [False, True])
def test_vectorized_tile_compositor_matches_reference_with_early_termination(white):
    rng = np.random.default_rng(83)
    p = np.zeros((175, 12), np.float32)
    p[:, :2] = rng.uniform(5, 13, (len(p), 2))
    p[:, 3] = p[:, 5] = .04
    p[:, 6:8] = rng.uniform(.05, 1., (len(p), 2))
    p[:, 8:11] = rng.uniform(0, 1.25, (len(p), 3))
    idx = np.tile(np.arange(len(p)), 2)
    ranges = np.array([[0, len(p)], [len(p), 2*len(p)]])
    got = blend_cpu(p, ranges, idx, 16, 21, white)
    t = torch.from_numpy(p)
    ref = _cpu_render(t, t[:0], torch.from_numpy(ranges), torch.from_numpy(idx),
                      torch.arange(2), 16, 21, white)
    expected = ref.permute(2, 0, 3, 1).reshape(16, 32, 3)[:, :21].numpy()
    np.testing.assert_allclose(got, expected, atol=1e-6)
