"""Rate-selectable in-band digital control for the experimental continuous XYZ channel."""
from __future__ import annotations

import hashlib
import lzma
import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import sibling_render_allocation as allocation
from .sibling_center_positions import HEADER as CENTER_HEADER
from .sibling_control import BOOT, PAYLOAD, PREFIX, SYNC, USES, PageWaveform, _INV, _MUL, _page
from .sibling_delivery import HEADER as SCENE_HEADER
from .sibling_geometry import decode_layout


SIZES = struct.Struct('<11I')
GROUP = 128


def compact_directory(directory):
    """Reorder the canonical fields losslessly before applying a single XZ stream."""
    magic, _, base_len, fine_len, _ = CENTER_HEADER.unpack_from(directory)
    if magic not in (allocation.FIXED, allocation.BLIND):
        raise ValueError('unsupported scene directory')
    base_end = CENTER_HEADER.size + base_len
    base = directory[CENTER_HEADER.size:base_end]
    layout_end = SCENE_HEADER.size + SCENE_HEADER.unpack_from(base)[1]
    layout, gains = base[SCENE_HEADER.size:layout_end], base[layout_end:]
    counts, _ = decode_layout(layout)
    fine = zlib.decompress(directory[base_end:base_end + fine_len])
    selector_start = len(directory) - (len(counts) + 3) // 4
    centers = zlib.decompress(directory[base_end + fine_len:selector_start])
    nscale = 3 * sum(np.count_nonzero(counts // width) for width in (2, 4, 8))
    increments = np.frombuffer(fine[nscale:], np.uint8)
    present = increments != 0
    fields = (directory[:CENTER_HEADER.size], base[:SCENE_HEADER.size], layout[:4],
              zlib.decompress(layout[4:]), gains[::2] + gains[1::2], fine[:nscale],
              np.packbits(present).tobytes(), increments[present].tobytes(), centers, directory[selector_start:])
    lengths = SIZES.pack(*(len(f) for f in fields), len(increments))
    return b'SRX1' + lzma.compress(lengths + b''.join(fields), preset=6)


def expand_directory(compact):
    if compact[:4] != b'SRX1':
        raise ValueError('unknown compact directory')
    decoder = lzma.LZMADecompressor()
    try:
        raw = decoder.decompress(compact[4:])
    except lzma.LZMAError as exc:
        raise ValueError('invalid compressed directory') from exc
    if not decoder.eof or decoder.unused_data or len(raw) < SIZES.size:
        raise ValueError('incorrect compact directory length')
    *sizes, n_inc = SIZES.unpack_from(raw)
    offsets = np.r_[SIZES.size, SIZES.size + np.cumsum(sizes)]
    if (offsets[-1] != len(raw) or sizes[:3] != [CENTER_HEADER.size, SCENE_HEADER.size, 4]
            or sizes[4] % 2 or sizes[6] != (n_inc + 7) // 8):
        raise ValueError('incorrect compact field lengths')
    outer, inner, crc, layout, planes, scales, bits, nonzero, centers, selectors = (
        raw[a:b] for a, b in zip(offsets, offsets[1:]))
    unpacked = np.unpackbits(np.frombuffer(bits, np.uint8))
    present = unpacked[:n_inc].astype(bool)
    if unpacked[n_inc:].any() or present.sum() != len(nonzero):
        raise ValueError('invalid sparse coordinate range mask')
    increments = np.zeros(n_inc, np.uint8)
    increments[present] = np.frombuffer(nonzero, np.uint8)
    gains = np.frombuffer(planes, np.uint8).reshape(2, -1).T.copy().tobytes()
    return (outer + inner + crc + zlib.compress(layout, 9) + gains
            + zlib.compress(scales + increments.tobytes(), 9) + zlib.compress(centers, 9) + selectors)


@dataclass(frozen=True)
class Profile:
    tag: bytes
    width: int
    parity: int
    repeat_level: int | None = None

    def uses(self, size):
        pages = (size + PAYLOAD - 1) // PAYLOAD
        groups = (pages + GROUP - 1) // GROUP
        return PREFIX + self.width * (pages + groups * self.parity)


# The fixed-width, triplicated bootstrap carries both page code and coordinate schedule.
PROFILES = {p.tag: p for p in (
    Profile(b'M101', 192, 2), Profile(b'M102', 272, 8), Profile(b'M104', 448, 12),
    Profile(b'R104', 448, 12, 10), Profile(b'H102', 272, 8, 9), Profile(b'L102', 272, 8, 4))}


@lru_cache(maxsize=3)
def page_codec(width):
    return PageWaveform(width)


def _matrix(n, p):
    return _INV[np.arange(GROUP, GROUP + p, dtype=np.uint8)[:, None] ^ np.arange(n, dtype=np.uint8)]


def _parity(data, matrix):
    return np.stack([np.bitwise_xor.reduce(_MUL[row[:, None], data], axis=0) for row in matrix])


def _restore(parts, p):
    n = len(parts) - p
    matrix = _matrix(n, p)
    data = np.zeros((n, PAYLOAD), np.uint8)
    missing = []
    for i, part in enumerate(parts[:n]):
        if part is None:
            missing.append(i)
        else:
            data[i] = np.frombuffer(part, np.uint8)
    present = [j for j, part in enumerate(parts[n:]) if part is not None]
    if len(missing) > len(present):
        raise ValueError('directory erasures exceed available parity')
    parities = _parity(data, matrix)
    if missing:
        used = present[:len(missing)]
        a = matrix[np.ix_(used, missing)].copy()
        rhs = np.stack([parities[j] ^ np.frombuffer(parts[n + j], np.uint8) for j in used])
        # Every square submatrix of this Cauchy matrix is invertible over GF(256).
        for k in range(len(missing)):
            pivot = k + np.flatnonzero(a[k:, k])[0]
            a[[k, pivot]], rhs[[k, pivot]] = a[[pivot, k]], rhs[[pivot, k]]
            inv = _INV[a[k, k]]
            a[k], rhs[k] = _MUL[inv, a[k]], _MUL[inv, rhs[k]]
            factors = a[:, k].copy()
            factors[k] = 0
            a ^= _MUL[factors[:, None], a[k:k+1]]
            rhs ^= _MUL[factors[:, None], rhs[k:k+1]]
        data[missing] = rhs
        parities = _parity(data, matrix)
    if any(parities[j].tobytes() != parts[n + j] for j in present):
        raise ValueError('directory parity mismatch')
    return data.tobytes()


def transmit(compact, profile):
    head = _page(BOOT.pack(profile.tag, len(compact), hashlib.sha256(compact).digest()), 0)
    header = page_codec(USES)._encode_pages([head])[0]
    pages = []
    for start in range(0, len(compact), GROUP * PAYLOAD):
        group = compact[start:start + GROUP * PAYLOAD]
        data = np.frombuffer(group + bytes(-len(group) % PAYLOAD), np.uint8).reshape(-1, PAYLOAD)
        for row in (*data, *_parity(data, _matrix(len(data), profile.parity))):
            pages.append(_page(row.tobytes(), 1 + len(pages)))
    body = page_codec(profile.width)._encode_pages(pages).ravel() if pages else np.empty(0, np.complex64)
    return np.concatenate((SYNC, header, header, header, body))


def receive(wire):
    """Return canonical directory, payload offset, erasures and the schedule read from the air."""
    wire = np.asarray(wire)
    if (wire.dtype != np.complex64 or wire.ndim != 1 or len(wire) < PREFIX
            or not np.isfinite(wire[:PREFIX]).all() or np.vdot(SYNC, wire[:len(SYNC)]).real < .65 * len(SYNC)):
        raise ValueError('directory synchronization failed')
    header = wire[len(SYNC):PREFIX].reshape(3, USES).mean(0, keepdims=True)
    block = page_codec(USES)._decode_pages(header, [0])[0]
    if block is None:
        raise ValueError('directory bootstrap checksum failed')
    tag, size, digest = BOOT.unpack(block)
    profile = PROFILES.get(tag)
    if profile is None or profile.uses(size) > len(wire):
        raise ValueError('unknown or truncated in-band profile')
    end = profile.uses(size)
    pages = wire[PREFIX:end].reshape(-1, profile.width)
    if not np.isfinite(pages).all():
        raise ValueError('invalid directory waveform')
    parts = []
    codec = page_codec(profile.width)
    for i in range(0, len(pages), 64):
        batch = pages[i:i+64]
        parts.extend(codec._decode_pages(batch, range(i + 1, i + len(batch) + 1)))
    group_size = GROUP + profile.parity
    data = b''.join(_restore(parts[i:i+group_size], profile.parity) for i in range(0, len(parts), group_size))
    if any(data[size:]) or hashlib.sha256(data[:size]).digest() != digest:
        raise ValueError('whole directory digest mismatch')
    return expand_directory(data[:size]), end, parts.count(None), profile
