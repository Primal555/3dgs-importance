"""同档点对的共享量程、档位序列、属性关联与配对验证。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.data import Geometry
from gaussian_jscc.online_geometry_scene import packet
from gaussian_jscc.pair_frame import BLOCK, TILE, arrange, chunks, read_schedule, source_order
from gaussian_jscc.pair_locality import _bands, _changes, check_order, compact_order
from gaussian_jscc.pair_locality_evaluation import verify_pair
from gaussian_jscc.sibling_position_channel import analyze


def test_batched_source_order_preserves_rows_and_every_odd_tail():
    rng = np.random.default_rng(515)
    labels = rng.integers(1, 4, (1300, BLOCK), dtype=np.uint8)
    lengths = np.arange(BLOCK+1)
    labels[:len(lengths)][np.arange(BLOCK) >= lengths[:, None]] = 0
    labels[800:900] = 0
    q = labels.ravel()[:-13]
    ids = np.flatnonzero(q)
    blocks, counts = np.unique(ids//BLOCK, return_counts=True)
    reference = ids.copy()
    for i, n in chunks(counts):
        pairs = ids[i:i+2*(n//2)].reshape(-1, 2).copy()
        swap = q[pairs[:, 0]] < q[pairs[:, 1]]
        pairs[swap] = pairs[swap, ::-1]
        high, low = q[pairs].astype(np.int64).T
        kind = high*(high-1)//2+low-1
        reference[i:i+2*len(pairs)] = pairs[np.argsort(kind, kind='stable')].ravel()
    for dtype in (np.int64, np.uint8):
        for actual, expected in zip(source_order(q.astype(dtype)), (reference, blocks, counts)):
            np.testing.assert_array_equal(actual, expected)
    assert all(not len(t) for t in source_order(np.zeros(BLOCK, dtype=np.int64)))


def direct(points, span):
    """按真实的树分解和每轴量程重新计算，独立核对快速交换公式。"""
    bands = analyze(points, np.array([len(points)]))
    score = length = 0.
    for j in (1, 2):
        band = bands[j] * span
        score += (len(band) * 2**(j-1) *
                  np.square(np.maximum(np.abs(band).max(0), span / 65535.)).sum())
        length += np.square(band).sum()
    return np.array([score, length])


def test_swap_scores_with_tail_and_tied_ranges():
    span = np.array([100., 4., 11.])
    points = np.random.default_rng(223).integers(0, 6, (61, 3)) / 5.
    centers = np.zeros((1, BLOCK//2, 3))
    centers[0, :30] = points[:60].reshape(30, 2, 3).mean(1) * span
    data = list(_bands(centers, np.array([61])))
    i, j = np.array([0, 1, 2, 20]), np.array([2, 6, 13, 23])
    score, size = _changes(data, centers, np.zeros_like(i), i, j, span/65535.)
    for k, (a, b) in enumerate(zip(i, j)):
        swapped = points.copy()
        swapped[2*a:2*a+2], swapped[2*b:2*b+2] = points[2*b:2*b+2], points[2*a:2*a+2]
        np.testing.assert_allclose([score[k], size[k]], direct(swapped, span) - direct(points, span),
                                   rtol=1.e-10, atol=1.e-9)


def test_preserves_public_schedule_and_pair_membership():
    rng = np.random.default_rng(136)
    labels = rng.integers(0, 4, 10*BLOCK + 3, dtype=np.int64)
    labels[:BLOCK] = 2
    labels[BLOCK:2*BLOCK] = 0
    labels[-3:] = [0, 1, 3]
    ids, _, counts, schedules = arrange(labels)
    q = labels[ids]
    span = np.array([2., 7., 15.])
    x = rng.random((len(q), 3))
    order = compact_order(x, counts, q, span)
    assert np.any(order != np.arange(len(order)))
    np.testing.assert_array_equal(order, compact_order(x, counts, q, span))
    check_order(order, counts, q)
    decoded = np.concatenate([read_schedule(data, counts[i*TILE:(i+1)*TILE])
                              for i, data in enumerate(schedules)])
    np.testing.assert_array_equal(decoded, q[order])
    for offset, n in zip(counts.cumsum()-counts, counts):
        if n >= 8:
            sl = slice(offset, offset+n)
            assert np.all(direct(x[order[sl]], span) <= direct(x[sl], span) + 1.e-9)


def test_short_tail_identity_and_reject_invalid_order():
    counts = np.arange(1, 8)
    n = sum(counts)
    order = compact_order(np.zeros((n, 3)), counts, np.ones(n, int), np.ones(3))
    np.testing.assert_array_equal(order, np.arange(n))
    counts = np.array([43, 16])
    for i, j in ((0, 1), (2, 32), (8, 43), (38, 40)):
        p = np.arange(59)
        p[i], p[j] = p[j], p[i]
        with pytest.raises(ValueError):
            check_order(p, counts, np.ones(59, int))
    q = np.ones(59, int)
    q[4] = 3
    p = np.arange(59)
    p[:2], p[4:6] = [4, 5], [0, 1]
    with pytest.raises(ValueError):
        check_order(p, counts, q)
    with pytest.raises(ValueError):
        check_order(np.zeros(59, int), counts, q)


def test_same_payload_and_same_noise_per_gaussian():
    class Attr:
        attr_mean = torch.zeros(8)
        attr_std = torch.ones(8)
        cfg = SimpleNamespace(position_delivery='quantized', position_bits=16)

        def set_scene_geometry(self, geom):
            self.semantic = SimpleNamespace(encode=lambda f, live: f)

        def encode(self, y, plan, snr, first_block, xyz):
            return y[:, :, 3:], xyz.mean(1)

        def symbol_mask(self, tiers, width):
            return torch.arange(width)[None, :] < (2*tiers)[:, None]

    gen = torch.Generator().manual_seed(677)
    raw = torch.rand((3*BLOCK-7, 11), generator=gen)
    geom = Geometry([0.]*3, [1.]*3, 16)
    scene = SimpleNamespace(grid=geom.quantize(raw[:, :3]).numpy(), raw=raw, geom=geom, blocks=3)
    args = scene, Attr(), 0, 3, 24, 7.25, 72, 2
    ref = packet(*args, attributes=True)
    order = compact_order(ref.points, ref.counts, ref.tiers.numpy(), geom.span.numpy())
    assert (order != np.arange(len(order))).any()
    changed = packet(*args, attributes=True, sender_order=order)
    np.testing.assert_array_equal(changed.points, ref.points[order])
    assert torch.equal(changed.tiers, ref.tiers) and torch.equal(changed.gains, ref.gains)
    assert torch.equal(changed.received, ref.received[order])
    assert changed.attribute_uses == ref.attribute_uses


def test_mismatched_draw_or_budget_rejected():
    spec = SimpleNamespace(snr=10., layout=44, draw=18, views=('a',))
    row = dict(scene='truck', step=8000, trial=0, snr=10., layout=44, draw=18,
               views=['a'], points=4, fields={'attributes': 32}, uses=32)
    assert verify_pair(row, 'truck', 8000, 0, spec, 4, row['fields']) == row
    for change in (dict(draw=1), dict(views=['b']), dict(uses=33), dict(fields={'pilot': 32})):
        with pytest.raises(ValueError):
            verify_pair({**row, **change}, 'truck', 8000, 0, spec, 4, row['fields'])
