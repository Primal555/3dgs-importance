import hashlib
import zlib

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from gaussian_jscc.sibling_center_positions import (CenterProfile, CenterRanges, _fit_phase, _tones,
                                                    center_schedule, pack_directory, unpack_directory)
from gaussian_jscc.sibling_control import LayoutWaveform, control_uses
from gaussian_jscc.sibling_delivery import make_directory, pack_attributes, receive
from gaussian_jscc.sibling_geometry import decode_layout, encode_layout
from gaussian_jscc.sibling_geometry_audit import center_error
from gaussian_jscc.sibling_local_positions import LocalProfile, schedule, wrap_directory
from gaussian_jscc.sibling_position_channel import RATES, PositionProfile, analyze, band_rows


def profile():
    base = PositionProfile(np.full((len(RATES), 3), .1), np.full(len(RATES), 2.5))
    fine = LocalProfile(base, np.full(3, .125), np.full(3, 2.5))
    return CenterProfile(fine, np.full(8, .125), np.full(8, 2.6))


def test_received_centers_use_only_paid_fields_preserve_fine_slots_and_verify_grid():
    rng = np.random.default_rng(752)
    q = rng.integers(0, 4, 4099)
    q[256:512] = 0
    layout, ids = encode_layout(q)
    counts, tiers = decode_layout(layout)
    unit = rng.integers(0, 65536, (len(tiers), 3))/65535.
    bands = analyze(unit, counts)
    p = profile()
    ranges = CenterRanges.from_source(bands, counts)
    cid = hashlib.sha256(b'fixed codec').hexdigest()
    directory = make_directory(layout, [0, 0, 0, 5, 2, 1], np.ones((len(counts), 3)), cid, p.local.base, unit)
    attr = pack_attributes(np.ones((len(unit), 48), np.complex64), tiers)
    old_header = control_uses(len(wrap_directory(directory, ranges.fine, p.local, 0)))
    total = sum(3*n*k for n, k in zip(band_rows(counts), RATES)) + sum(np.count_nonzero(d) for d in ranges.fine.increments)
    cap = old_header + len(attr) + total - 11
    old_keep, old_uses = schedule(ranges.fine, counts, cap-old_header-len(attr))
    payload, m = pack_directory(directory, ranges, p, cap)
    old, low, high, bound = unpack_directory(payload, p)
    assert old == directory and bound == cap and m == len(low)
    observed = CenterRanges.parse(low, high, counts)
    for level in range(3, len(RATES)):
        assert np.all(abs(bands[level]) <= observed.bound(level, len(bands[level])) + 1e-12)
    control = LayoutWaveform()
    with threadpool_limits(2):
        head = control.transmit(payload)
        fine, upper, n = center_schedule(observed, counts, cap, len(old), len(low), len(head), len(attr))
        assert sum(np.count_nonzero(~x) for x in upper) == len(head)-old_header > 0
        assert n + len(head) + len(attr) == cap
        for current, previous in zip(fine, old_keep):
            np.testing.assert_array_equal(current, previous)
        upper_uses = sum(3*rows*k for rows, k in zip(band_rows(counts)[3:], RATES[3:]))
        fine_uses = old_uses - upper_uses
        for finite in (True, False):
            options = dict(snr=10., noiseless=finite, seed=43, paired_ids=ids)
            signal = p.transmit(bands, counts, ranges, (fine, upper), **options)
            old_signal = p.local.transmit(bands, counts, ranges.fine, old_keep, **options)
            assert len(signal) == n
            np.testing.assert_array_equal(signal[:fine_uses], old_signal[:fine_uses])
            wire = np.r_[head, signal, attr]
            got = receive(wire, control, p, cid, diagnostic=not finite)
            assert got.exact_xyz16 == finite and sum(got.uses) == cap
            np.testing.assert_array_equal(got.tiers, tiers)
            np.testing.assert_array_equal(pack_attributes(got.attributes, got.tiers), attr)
            if finite:
                np.testing.assert_array_equal(got.unit, unit)
                np.testing.assert_allclose(abs(signal), 1., atol=1e-6)
            else:
                with pytest.raises(ValueError, match='withheld'):
                    receive(wire, control, p, cid)
        with pytest.raises(ValueError, match='length'):
            receive(wire[:-1], control, p, cid)
    with pytest.raises(ValueError, match='profile'):
        unpack_directory(payload, p.local)
    with pytest.raises(ValueError, match='center range length'):
        CenterRanges.parse(low, high+b'garbage', counts)
    with pytest.raises(ValueError, match='exceeds'):
        damaged = bytearray(zlib.decompress(high))
        damaged[0] = 17
        CenterRanges.parse(low, zlib.compress(damaged), counts)
    with pytest.raises(ValueError, match='budget'):
        center_schedule(observed, counts, cap, len(old), len(low), len(head)+total, len(attr))


@pytest.mark.parametrize('live', [0, 1, 9, 17])
def test_partial_tail_and_empty_center_bands(live):
    p = profile()
    counts = np.array([0, live, 0])
    rng = np.random.default_rng(13)
    unit = rng.integers(0, 65536, (live, 3))/65535.
    bands = analyze(unit, counts)
    r = CenterRanges.from_source(bands, counts)
    observed = CenterRanges.parse(r.fine.serialize(), r.serialize(), counts)
    low, high, uses = center_schedule(observed, counts, 99999, 250, len(r.fine.serialize()), 4096, 48*live)
    signal = p.transmit(bands, counts, r, (low, high), snr=10, seed=4, noiseless=True)
    assert len(signal) == uses
    np.testing.assert_array_equal(np.rint(p.receive(signal, counts, observed, (low, high))*65535), np.rint(unit*65535))


def test_later_observations_resolve_an_ambiguous_early_phase():
    f = _tones(8, 2.6)
    x = np.array([-.91, -.27, .38, .86])
    wave = np.exp(1j * x[:, None] * f)
    wave[:, 1] *= np.exp(1.5j)
    np.testing.assert_allclose(_fit_phase(wave, f), x, atol=.0001, rtol=0)


def test_center_error_weights_partial_groups_by_the_number_of_points():
    counts = np.array([13, 0, 2])
    widths = np.array([8, 4, 1, 2])
    source = np.full((int(counts.sum()), 3), .5)
    changes = np.array([[.001, 0, 0], [0, .03, 0], [.02, 0, 0], [0, 0, .01]])
    shift = np.repeat(changes, widths, axis=0)
    got = source + shift
    got[:2, 0] += [.008, -.008]
    span = np.array([2., 3., 4.])
    stats, common = center_error(source, got, counts, span)
    np.testing.assert_allclose(common, shift, atol=1e-15)
    assert stats['group_count'] == len(widths)
    assert stats['point_weighted_rmse'] == pytest.approx(np.sqrt(np.mean(np.sum((shift*span)**2, axis=1))))
