"""Pair Gaussian positions and progressive attribute records inside original Morton blocks."""
from __future__ import annotations

import math
import struct
import zlib

import numpy as np


BLOCK = 256
WIDTHS = (1, 2, 4, 8)
TYPES = {1: 3, 2: 6, 4: 21, 8: 231}
HEADER = struct.Struct('<4sBI')


def _pack(values, bits):
    shifts = np.arange(bits - 1, -1, -1)
    return np.packbits((values[:, None] >> shifts) & 1).tobytes()


def _unpack(data, count, bits):
    if len(data) != (count * bits + 7) // 8:
        raise ValueError('truncated layout field')
    packed = np.unpackbits(np.frombuffer(data, np.uint8))
    if packed[count * bits:].any():
        raise ValueError('nonzero padding in layout')
    return packed[:count * bits].reshape(count, bits) @ (1 << np.arange(bits - 1, -1, -1))


def group_starts(counts):
    """Keep original computational blocks. A tail uses its binary decomposition."""
    by_width = {w: [] for w in WIDTHS}
    first = 0
    for value in counts:
        remaining = int(value)
        for w in reversed(WIDTHS):
            number, remaining = divmod(remaining, w)
            by_width[w].extend(range(first, first + w * number, w))
            first += w * number
    return {w: np.asarray(ids, dtype=np.int64) for w, ids in by_width.items()}


def _canonical(labels, indices):
    ranks = labels.astype(np.int64) - 1
    slots = indices[:, :, None]
    while ranks.shape[1] > 1:
        left, right = ranks[:, ::2], ranks[:, 1::2]
        exchange = (left < right)[:, :, None]
        a, b = slots[:, ::2], slots[:, 1::2]
        slots = np.concatenate((np.where(exchange, b, a), np.where(exchange, a, b)), axis=2)
        hi = np.maximum(left, right)
        ranks = hi * (hi + 1) // 2 + np.minimum(left, right)
    return ranks[:, 0], slots[:, 0]


def _expand(ranks, width):
    if ((ranks < 0) | (ranks >= TYPES[width])).any():
        raise ValueError('invalid group type')
    children = ranks[:, None]
    while width > 1:
        high = np.floor((np.sqrt(8 * children + 1) - 1) / 2).astype(np.int64)
        low = children - high * (high + 1) // 2
        children = np.stack((high, low), axis=-1).reshape(len(ranks), 2 * children.shape[1])
        width //= 2
    return children + 1


def _checked_body(mode, count, fields):
    raw = HEADER.pack(b'SGT1', int(mode), count) + b''.join(fields)
    return struct.pack('<I', zlib.crc32(raw)) + zlib.compress(raw, 9)


def encode_layout(q, *, siblings=True):
    """q is in source Morton order. Only the sender receives the association indices."""
    q = np.asarray(q)
    if q.ndim != 1 or q.dtype.kind not in 'iu' or ((q < 0) | (q > 3)).any() or len(q) > 0xffffffff:
        raise ValueError('expected q0..q3 in original block order')
    original = np.flatnonzero(q)
    nblocks = (len(q) + BLOCK - 1) // BLOCK
    counts = np.bincount(original // BLOCK, minlength=nblocks)
    fields = [_pack(counts, 9)]
    live = q[original].astype(np.int64)
    if not siblings:
        digits = np.pad(live - 1, (0, (-len(live)) % 5)).reshape(-1, 5)
        fields.append((digits @ (3 ** np.arange(5))).astype(np.uint8).tobytes())
        return _checked_body(False, len(q), fields), original
    visit = np.empty(len(live), dtype=np.int64)
    for width, starts in group_starts(counts).items():
        slots = starts[:, None] + np.arange(width)
        ranks, order = _canonical(live[slots], slots)
        visit[slots] = order
        fields.append(_pack(ranks, (TYPES[width] - 1).bit_length()))
    return _checked_body(True, len(q), fields), original[visit]


def decode_layout(packet):
    """Recover block membership and the exact active-tier sequence from received bytes."""
    if len(packet) < 6:
        raise ValueError('truncated layout')
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(packet[4:])
    except zlib.error as exc:
        raise ValueError('damaged layout') from exc
    if (not decoder.eof or decoder.unused_data or len(raw) < HEADER.size
            or zlib.crc32(raw) != struct.unpack_from('<I', packet)[0]):
        raise ValueError('layout integrity failure')
    magic, mode, n = HEADER.unpack_from(raw)
    if magic != b'SGT1' or mode not in (0, 1):
        raise ValueError('unknown layout')
    groups = (n + BLOCK - 1) // BLOCK
    offset = HEADER.size
    length = (groups * 9 + 7) // 8
    counts = _unpack(raw[offset:offset + length], groups, 9)
    offset += length
    if (counts > BLOCK).any() or (groups and counts[-1] > n - (groups - 1) * BLOCK):
        raise ValueError('block occupancy exceeds source block')
    total = int(counts.sum())
    if mode == 0:
        values = np.frombuffer(raw[offset:], np.uint8).astype(np.int64)
        if len(values) != (total + 4) // 5 or (values >= 243).any():
            raise ValueError('invalid ordered tier stream')
        q = ((values[:, None] // (3 ** np.arange(5))) % 3).ravel()
        if q[total:].any():
            raise ValueError('invalid ordered tier padding')
        return counts, (q[:total] + 1).astype(np.uint8)
    starts = group_starts(counts)
    expected = sum((len(v) * (TYPES[w] - 1).bit_length() + 7) // 8 for w, v in starts.items())
    if offset + expected != len(raw):
        raise ValueError('incorrect group-type stream length')
    q = np.empty(total, np.uint8)
    for w, ids in starts.items():
        bits = (TYPES[w] - 1).bit_length()
        size = (len(ids) * bits + 7) // 8
        ranks = _unpack(raw[offset:offset + size], len(ids), bits)
        q[ids[:, None] + np.arange(w)] = _expand(ranks, w)
        offset += size
    return counts, q


def _masses(counts, step, capacity):
    return np.clip(counts[:, None] - np.arange(0, capacity, step), 0, step)


def split_centers(xyz, counts, capacity=BLOCK):
    """A weighted midpoint and signed half-differences. An unpaired child passes through."""
    xyz = np.asarray(xyz, dtype=np.float64)
    counts = np.asarray(counts)
    if (counts.ndim != 1 or counts.dtype.kind not in 'iu' or (counts < 0).any()
            or capacity < 1 or capacity & (capacity - 1) or (counts > capacity).any()
            or xyz.shape != (counts.sum(), 3) or not np.isfinite(xyz).all()):
        raise ValueError('invalid positions or block counts')
    values = np.zeros((len(counts), capacity, 3))
    values[np.arange(capacity) < counts[:, None]] = xyz
    details = []
    for j in range(int(math.log2(capacity))):
        mass = _masses(counts, 1 << j, capacity)
        a, b = values[:, ::2], values[:, 1::2]
        left, right = mass[:, ::2], mass[:, 1::2]
        details.append((a - b)[right > 0] * 0.5)
        values = (a * left[:, :, None] + b * right[:, :, None]) / np.maximum(left + right, 1)[:, :, None]
    return values[counts > 0, 0], details


def join_centers(roots, details, counts, capacity=BLOCK):
    counts = np.asarray(counts)
    roots = np.asarray(roots, dtype=np.float64)
    if (counts.ndim != 1 or counts.dtype.kind not in 'iu' or (counts < 0).any() or (counts > capacity).any()
            or capacity < 1 or capacity & (capacity - 1)
            or roots.shape != (np.count_nonzero(counts), 3) or len(details) != int(math.log2(capacity))
            or not np.isfinite(roots).all()):
        raise ValueError('invalid received geometry roots')
    values = np.zeros((len(counts), 1, 3))
    values[counts > 0, 0] = roots
    for j in reversed(range(len(details))):
        mass = _masses(counts, 1 << j, capacity)
        left, right = mass[:, ::2], mass[:, 1::2]
        pairs = right > 0
        detail = np.asarray(details[j], dtype=np.float64)
        if detail.shape != (np.count_nonzero(pairs), 3) or not np.isfinite(detail).all():
            raise ValueError('incorrect received geometry band')
        out = np.repeat(values, 2, axis=1)
        weight = (right[pairs] / (left + right)[pairs])[:, None]
        out[:, ::2][pairs] += 2 * weight * detail
        out[:, 1::2][pairs] -= 2 * (1 - weight) * detail
        values = out
    return values[np.arange(capacity) < counts[:, None]]
