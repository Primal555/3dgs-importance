"""Local pair lanes and the in-band framing grammar for progressive Gaussian records."""
import math
import struct
import zlib
from functools import lru_cache

import numpy as np
from scipy.linalg import hadamard

from .sibling_control import SYNC
from .sibling_geometry import BLOCK


CHUNK, TILE = 32, 8  # Live rows per spatial chunk; original nonempty blocks per integrity check.
PAIRS = np.asarray([(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)], np.uint8)
BOOT = struct.Struct('<4sB3xI')
RANGE_BOOT = struct.Struct('<4sBBBBI')
# Preinstalled triplet codecs, no enhancement observations. Same protected header length.
RANGE_MODES = {1: (1, 0, 1), 2: (1, 0, 2)}
CHANNELS = (4, 8, 16)


def chunks(counts):
    start = 0
    for count in counts:
        for local in range(0, int(count), CHUNK):
            n = min(CHUNK, int(count) - local)
            yield start + local, n
        start += int(count)


@lru_cache(maxsize=CHUNK+1)
def rank_width(n):
    return (math.comb(n//2 + 5, 5) - 1).bit_length()


def rank_lanes(lengths):
    bars = np.cumsum(lengths)[:5] + np.arange(5)
    return sum(math.comb(int(b), j+1) for j, b in enumerate(bars))


@lru_cache(maxsize=30000)
def lane_labels(n, rank):
    pairs = n // 2
    if not 0 <= rank < math.comb(pairs + 5, 5):
        raise ValueError('invalid pair-lane lengths')
    bars = [0] * 5
    top = pairs + 4
    for k in range(5, 0, -1):
        while math.comb(top, k) > rank:
            top -= 1
        bars[k-1] = top
        rank -= math.comb(top, k)
        top -= 1
    lengths = np.diff([-1, *bars, pairs+5])-1
    return np.repeat(PAIRS, lengths, axis=0).ravel()


def source_order(q):
    """Order source points inside each block without constructing any side message."""
    q = np.asarray(q)
    if q.ndim != 1 or q.dtype.kind not in 'iu' or (q > 3).any() or (q < 0).any():
        raise ValueError('expected a q0..q3 tier vector')
    ids = np.flatnonzero(q)
    original, counts = np.unique(ids // BLOCK, return_counts=True)
    order = ids.copy()
    # 仍在每个原块的 32 点段内稳定排序。批量处理段，奇数尾点留在原槽。
    lengths = np.minimum(counts[:, None] - np.arange(0, BLOCK, CHUNK), CHUNK)
    lengths = lengths[lengths > 0]
    starts = lengths.cumsum() - lengths
    lanes = np.arange(CHUNK//2)
    for i in range(0, len(starts), 8192):
        part = slice(i, i+8192)
        valid = lanes < lengths[part, None]//2
        left = (starts[part, None] + 2*lanes)[valid]
        x, y = q[ids[left]], q[ids[left+1]]
        # 六种点对按高档、低档的字典序排列。无效槽始终排在末尾。
        keys = np.full(valid.shape, 255, dtype=np.uint8)
        keys[valid] = 4*np.maximum(x, y) + np.minimum(x, y)
        rank = np.argsort(keys, axis=1, kind='stable')
        source = (starts[part, None] + 2*rank)[valid]
        a, b = ids[source], ids[source+1]
        swap = q[a] < q[b]
        order[left] = np.where(swap, b, a)
        order[left+1] = np.where(swap, a, b)
    return order, original, counts


def arrange(q):
    """Return sender indices, nonempty original blocks and one packed length schedule per tile."""
    q = np.asarray(q)
    order, original, counts = source_order(q)
    schedules = []
    offset = 0
    for first in range(0, len(counts), TILE):
        group = counts[first:first+TILE]
        bits = []
        for local, n in chunks(group):
            i = offset + local
            pairs = order[i:i+2*(n//2)].reshape(-1, 2)
            high, low = q[pairs].astype(np.int64).T
            kind = high * (high-1)//2 + low-1
            width = rank_width(n)
            rank = rank_lanes(np.bincount(kind, minlength=6))
            if width:
                bits.extend((rank >> j) & 1 for j in range(width-1, -1, -1))
            if n % 2:
                tail = int(q[order[i+n-1]])-1
                bits.extend((tail >> 1, tail & 1))
        schedules.append(np.packbits(np.asarray(bits, np.uint8)).tobytes())
        offset += int(group.sum())
    return order, original, counts, schedules


def schedule_size(counts):
    return (sum(rank_width(n) + 2*(n % 2) for _, n in chunks(counts))+7)//8


def read_schedule(payload, counts):
    if len(payload) != schedule_size(counts):
        raise ValueError('wrong pair schedule size')
    bits = np.unpackbits(np.frombuffer(payload, np.uint8))
    tiers = np.empty(sum(counts), np.uint8)
    pos = 0
    for start, n in chunks(counts):
        width = rank_width(n)
        rank = 0
        for bit in bits[pos:pos+width]:
            rank = (rank << 1) | int(bit)
        pos += width
        tiers[start:start+2*(n//2)] = lane_labels(n, rank)
        if n % 2:
            tail = 1 + 2*int(bits[pos]) + int(bits[pos+1])
            if tail > 3:
                raise ValueError('invalid singleton tier')
            tiers[start+n-1] = tail
            pos += 2
    if bits[pos:].any():
        raise ValueError('nonzero pair schedule padding')
    return tiers


def checked(payload, sequence):
    return payload + struct.pack('<I', zlib.crc32(payload, zlib.crc32(struct.pack('<i', sequence))))


@lru_cache(maxsize=3)
def walsh(width):
    if width not in CHANNELS:
        raise ValueError('unknown framing waveform')
    return hadamard(width, dtype=np.int8).astype(np.float32)


def signal_size(nbytes, width):
    bits = (4*width).bit_length()-1
    return ((8*nbytes+bits-1)//bits)*width


def signal(payload, width):
    """A framing token selects a Walsh pilot row and its quadrant. No source parameters enter here."""
    bits = np.unpackbits(np.frombuffer(payload, np.uint8))
    k = (4*width).bit_length()-1
    bits = np.pad(bits, (0, -len(bits) % k)).reshape(-1, k)
    codes = bits @ (1 << np.arange(k-1, -1, -1))
    phase = np.array([1, 1j, -1, -1j], np.complex64)
    return (walsh(width)[codes//4] * phase[codes % 4, None]).ravel()


def read_signal(wire, offset, nbytes, width, sequence):
    end = offset + signal_size(nbytes+4, width)
    if end > len(wire):
        raise ValueError('truncated framing field')
    rows = wire[offset:end].reshape(-1, width)
    corr = rows @ walsh(width).T
    scores = np.maximum(abs(corr.real), abs(corr.imag))
    indices = scores.argmax(axis=1)
    best = corr[np.arange(len(rows)), indices]
    phases = np.where(abs(best.real) >= abs(best.imag), 2*(best.real < 0), 1+2*(best.imag < 0))
    codes = 4*indices+phases
    k = (4*width).bit_length()-1
    bits = ((codes[:, None] >> np.arange(k-1,-1,-1)) & 1).astype(np.uint8).ravel()
    raw = np.packbits(bits[:8*(nbytes+4)]).tobytes()
    if bits[8*(nbytes+4):].any() or checked(raw[:-4], sequence) != raw:
        raise ValueError('framing checksum failed')
    return raw[:-4], end


def framing(counts, spans, schedules, width, copies, *, neural_ranges=False, range_slot=1):
    mode = 2*CHANNELS.index(width)+copies-1
    magic = b'PFR1' if len(counts) else b'PFE1'
    if neural_ranges:
        if range_slot not in RANGE_MODES:
            raise ValueError('unknown range model slot')
        header = RANGE_BOOT.pack(b'PFR2' if len(counts) else b'PFE2', mode, *RANGE_MODES[range_slot], len(counts))
    else:
        header = BOOT.pack(magic, mode, len(counts))
    boot = signal(checked(header, -2), 16)
    if not len(counts):
        return np.concatenate((SYNC, boot))
    primary = (np.asarray(counts)-1).astype(np.uint8).tobytes() + np.asarray(spans, '<u4').tobytes()
    protected = signal(checked(primary, -1), width)
    return np.concatenate([SYNC, boot, protected, *[signal(checked(s, i), width) for i, s in enumerate(schedules)]])


def parse_frame(wire, *, neural_ranges=False, range_slot=1):
    if (wire.ndim != 1 or wire.dtype != np.complex64 or len(wire) < len(SYNC)
            or not np.isfinite(wire).all() or np.vdot(SYNC, wire[:len(SYNC)]).real < .65*len(SYNC)):
        raise ValueError('invalid burst or synchronization')
    bootstrap, start = read_signal(wire, len(SYNC), BOOT.size, 16, -2)
    magic, mode, n = BOOT.unpack(bootstrap)
    if neural_ranges:
        if RANGE_BOOT.unpack(bootstrap)[2:5] != RANGE_MODES.get(range_slot) or magic not in (b'PFR2', b'PFE2'):
            raise ValueError('range model or frame version mismatch')
        magic = magic[:3] + b'1'
    if magic not in (b'PFR1',b'PFE1') or mode >= 2*len(CHANNELS):
        raise ValueError('unknown burst schedule')
    width, copies = CHANNELS[mode//2], 1+mode%2
    if magic == b'PFE1':
        if n or len(wire) != start:
            raise ValueError('invalid empty scene or trailing symbols')
        return np.empty(0,np.int64), np.empty(0,np.uint8), np.empty(0,'<u4'), [], width, copies, start
    nt = (n+TILE-1)//TILE
    primary, start = read_signal(wire, start, n+4*nt, width, -1)
    counts = np.frombuffer(primary[:n], np.uint8).astype(np.int64)+1
    spans = np.frombuffer(primary[n:], '<u4')
    groups, valid = [], []
    for i in range(nt):
        group = counts[i*TILE:(i+1)*TILE]
        size = schedule_size(group)
        end = start + signal_size(size+4, width)
        if end > len(wire):
            raise ValueError('truncated tile schedule')
        try:
            payload, _ = read_signal(wire, start, size, width, i)
            q = read_schedule(payload, group)
        except ValueError:
            q = np.ones(group.sum(), np.uint8)
            valid.append(False)
        else:
            valid.append(True)
        groups.append(q)
        start = end
    tiers = np.concatenate(groups) if groups else np.empty(0, np.uint8)
    return counts, tiers, spans, valid, width, copies, start
