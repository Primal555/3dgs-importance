import hashlib

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from gaussian_jscc import sibling_adaptive_control as control, sibling_render_allocation as allocation
from gaussian_jscc.sibling_center_positions import CenterProfile, CenterRanges
from gaussian_jscc.sibling_control import PAYLOAD, PREFIX, control_uses
from gaussian_jscc.sibling_delivery import make_directory, pack_attributes, receive_sections
from gaussian_jscc.sibling_geometry import decode_layout, encode_layout
from gaussian_jscc.sibling_local_positions import LocalProfile, wrap_directory
from gaussian_jscc.sibling_position_channel import RATES, PositionProfile, analyze, band_rows


def test_shortened_cauchy_groups_can_lose_any_parities_and_data():
    rng = np.random.default_rng(18)
    for n, parity in ((1, 2), (67, 8), (128, 12)):
        data = rng.integers(256, size=(n, PAYLOAD), dtype=np.uint8)
        extra = control._parity(data, control._matrix(n, parity))
        pages = [r.tobytes() for r in (*data, *extra)]
        for j in rng.choice(len(pages), parity, replace=False):
            pages[j] = None
        assert control._restore(pages, parity) == data.tobytes()
        pages[next(i for i, p in enumerate(pages) if p is not None)] = None
        with pytest.raises(ValueError, match='erasures'):
            control._restore(pages, parity)


def test_adaptive_modes_decode_one_burst_and_charge_each_extra_axis():
    rng = np.random.default_rng(13)
    q = rng.integers(4, size=12033)
    q[256:512] = 0
    layout, ids = encode_layout(q)
    counts, tiers = decode_layout(layout)
    grid = rng.integers(65536, size=(len(ids), 3)) / 65535.
    bands = analyze(grid, counts)
    ranges = CenterRanges.from_source(bands, counts)
    base = PositionProfile(np.full((len(RATES), 3), .2), np.full(len(RATES), 2.5))
    local = LocalProfile(base, np.full(3, .125), np.full(3, 2.5))
    profile = CenterProfile(local, np.full(8, .125), np.full(8, 2.6))
    cid = hashlib.sha256(b'adaptive-test').hexdigest()
    directory = make_directory(layout, np.array([0, 0, 0, 5, 7, 9]), np.ones((len(counts), 3)), cid, base, grid)
    attr = pack_attributes(np.ones((len(ids), 48), np.complex64), tiers)
    cap = control_uses(len(wrap_directory(directory, ranges.fine, local, 0))) + len(attr)
    cap += sum(3*n*k for n, k in zip(band_rows(counts), RATES)) + sum(np.count_nonzero(x) for x in ranges.fine.increments) - 500
    choices = rng.integers(4, size=len(counts))
    canonical = allocation.directory(directory, ranges, profile, cap, choices)
    quota, upper, n_xyz = allocation.budget(counts, ranges, cap, len(directory), len(ranges.fine.serialize()),
                                            len(canonical), len(attr))
    keep = allocation.TemplateBank(counts, ranges, [5, 7, 9]).mask(choices, quota), upper
    compact = control.compact_directory(canonical)
    assert control.expand_directory(compact) == canonical
    with pytest.raises(ValueError):
        control.expand_directory(compact + b'x')
    with threadpool_limits(2):
        for mode in control.PROFILES.values():
            head = control.transmit(compact, mode)
            assert len(head) == mode.uses(len(compact))
            geo = profile.transmit(bands, counts, ranges, keep, snr=10, seed=8, noiseless=True,
                                   repeat_level=mode.repeat_level)
            wire = np.r_[head, geo, attr]
            decoded, start, erased, received_mode = control.receive(wire)
            assert (decoded, start, erased, received_mode) == (canonical, len(head), 0, mode)
            rec = receive_sections(decoded, start, erased, wire, profile, cid, repeat_level=received_mode.repeat_level)
            extra = 0 if mode.repeat_level is None else bands[mode.repeat_level].size
            assert rec.uses == (len(head), n_xyz + extra, len(attr))
            np.testing.assert_array_equal(rec.unit, grid)
            np.testing.assert_array_equal(rec.tiers, tiers)
        with pytest.raises(ValueError, match='truncated'):
            control.receive(head[:-1])
        with pytest.raises(ValueError, match='synchronization'):
            control.receive(head[:PREFIX-1])
