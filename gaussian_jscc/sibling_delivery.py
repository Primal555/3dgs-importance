"""Single-burst experimental delivery. Only the sender sees original Gaussian indices."""
import hashlib
import struct
from dataclasses import dataclass

import numpy as np

from .sibling_center_positions import MAGIC as CENTER_MAGIC, CenterProfile, CenterRanges, center_schedule, unpack_directory
from .sibling_geometry import decode_layout
from .sibling_local_positions import MAGIC as LOCAL_MAGIC, LocalProfile, LocalRanges, schedule, unwrap_directory
from .sibling_position_channel import RATES, band_rows, complex_noise
from . import sibling_render_allocation as allocation


HEADER = struct.Struct('<4sI6f32s32s32s')
SEGMENTS = ((0, 8), (8, 24), (24, 48))


def profile_digest(profile):
    raw = profile.scales.astype('<f8').tobytes() + profile.ratios.astype('<f8').tobytes()
    return hashlib.sha256(raw).digest()


def grid_digest(unit):
    scaled = np.rint(np.asarray(unit, np.float64) * 65535)
    if not np.isfinite(scaled).all() or ((scaled < 0) | (scaled > 65535)).any():
        return None
    return hashlib.sha256(scaled.astype('<u2').tobytes()).digest()


def _gain_mask(counts, tiers):
    blocks = np.repeat(np.arange(len(counts)), counts)
    highest = np.zeros(len(counts), np.uint8)
    np.maximum.at(highest, blocks, tiers)
    return highest[:, None] >= np.arange(1, 4)


def make_directory(layout, bounds, gains, codec_id, profile, unit):
    counts, tiers = decode_layout(layout)
    gains = np.asarray(gains)
    if gains.shape != (len(counts), 3) or np.shape(unit) != (int(counts.sum()), 3):
        raise ValueError('inconsistent sender layout')
    bounds = np.asarray(bounds, np.float32)
    if bounds.shape != (6,) or not np.isfinite(bounds).all() or (bounds[3:] <= 0).any():
        raise ValueError('invalid geometry bounds')
    digest = grid_digest(unit)
    if digest is None:
        raise ValueError('source coordinates outside XYZ16 grid')
    selected = gains[_gain_mask(counts, tiers)]
    values = selected.astype('<f2')
    if not np.isfinite(values).all() or (values <= 0).any() or not np.array_equal(selected, values):
        raise ValueError('block gains must be positive exact binary16 values')
    header = HEADER.pack(b'SGD1', len(layout), *bounds, bytes.fromhex(codec_id), profile_digest(profile), digest)
    return header + layout + values.tobytes()


def _read_directory(payload, codec_id, profile):
    if len(payload) < HEADER.size:
        raise ValueError('incomplete scene directory')
    magic, n, *fields = HEADER.unpack_from(payload)
    bounds = np.asarray(fields[:6], np.float32)
    if (magic != b'SGD1' or fields[6] != bytes.fromhex(codec_id) or fields[7] != profile_digest(profile)
            or not np.isfinite(bounds).all() or np.any(bounds[3:] <= 0)):
        raise ValueError('incorrect directory, shared model or bounds')
    end = HEADER.size + n
    counts, tiers = decode_layout(payload[HEADER.size:end])
    mask = _gain_mask(counts, tiers)
    if len(payload) != end + 2 * int(mask.sum()):
        raise ValueError('incorrect length for block gains')
    gains = np.ones((len(counts), 3), np.float32)
    gains[mask] = np.frombuffer(payload[end:], '<f2')
    if not np.isfinite(gains).all() or (gains <= 0).any():
        raise ValueError('invalid received block gains')
    return counts, tiers, bounds, gains, fields[8]


def pack_attributes(symbols, tiers):
    """Place base and enhancement sections consecutively, charging only active complex symbols."""
    if symbols.shape != (len(tiers), 48) or symbols.dtype != np.complex64:
        raise ValueError('invalid source attribute symbols')
    return np.concatenate([symbols[tiers >= tier, lo:hi].ravel()
                           for tier, (lo, hi) in enumerate(SEGMENTS, 1)])


def unpack_attributes(wave, tiers):
    rows = np.zeros((len(tiers), 48), np.complex64)
    offset = 0
    for tier, (lo, hi) in enumerate(SEGMENTS, 1):
        mask = tiers >= tier
        end = offset + int(mask.sum()) * (hi - lo)
        if end > len(wave):
            raise ValueError('truncated attribute waveform')
        rows[mask, lo:hi] = wave[offset:end].reshape(-1, hi - lo)
        offset = end
    if offset != len(wave) or not np.isfinite(wave).all():
        raise ValueError('malformed attribute waveform')
    return rows


@dataclass
class Received:
    counts: np.ndarray
    tiers: np.ndarray
    bounds: np.ndarray
    gains: np.ndarray
    unit: np.ndarray
    attributes: np.ndarray
    exact_xyz16: bool
    erased_control_pages: int
    uses: tuple


def receive(wire, control, profile, codec_id, *, diagnostic=False, blind=None, allow_lossy_xyz=False):
    """The strict receiver withholds the scene on any unverified XYZ16 position.

    Diagnostic callers can inspect the tentative positions to measure lossy geometry.
    Directory corruption always rejects the scene before any attribute is assigned.
    """
    payload, start, erasures = control.receive(wire)
    return receive_sections(payload, start, erasures, wire, profile, codec_id, diagnostic=diagnostic,
                            blind=blind, allow_lossy_xyz=allow_lossy_xyz)


def receive_sections(payload, start, erasures, wire, profile, codec_id, *, diagnostic=False, blind=None,
                     allow_lossy_xyz=False, repeat_level=None):
    """Decode geometry and attributes after the in-band directory has been recovered."""
    local = payload.startswith(LOCAL_MAGIC)
    centers = payload.startswith(CENTER_MAGIC)
    template = payload.startswith((allocation.FIXED, allocation.BLIND))
    if repeat_level is not None and (not template or not 3 <= repeat_level < len(RATES)):
        raise ValueError('invalid repeated center level')
    size = len(payload)
    if template:
        payload, fine_bytes, center_tail, cap = allocation.read_directory(payload, profile, blind)
    elif centers:
        payload, fine_bytes, center_bytes, budget = unpack_directory(payload, profile)
    elif local:
        payload, extension, split, budget = unwrap_directory(payload, profile)
    local_profile = profile.local if isinstance(profile, CenterProfile) else profile
    base_profile = local_profile.base if isinstance(local_profile, LocalProfile) else local_profile
    counts, tiers, bounds, gains, digest = _read_directory(payload, codec_id, base_profile)
    n_attr = sum(int((tiers >= j).sum()) * (hi - lo) for j, (lo, hi) in enumerate(SEGMENTS, 1))
    if template:
        center_bytes, choices = allocation.split_selectors(center_tail, len(counts))
        ranges = CenterRanges.parse(fine_bytes, center_bytes, counts)
        available, upper, n_geo = allocation.budget(counts, ranges, cap, len(payload), len(fine_bytes),
                                                    size, n_attr)
        bank = allocation.TemplateBank(counts, ranges, bounds[3:])
        keep = bank.mask(choices, available), upper
        if repeat_level is not None:
            n_geo += upper[repeat_level - 3].size
    elif centers:
        ranges = CenterRanges.parse(fine_bytes, center_bytes, counts)
        fine, upper, n_geo = center_schedule(ranges, counts, budget, len(payload), len(fine_bytes), start, n_attr)
        keep = fine, upper
    elif local:
        ranges = LocalRanges.parse(extension, counts, split)
        keep, n_geo = schedule(ranges, counts, budget - start - n_attr)
    else:
        n_geo = sum(3 * n * k for n, k in zip(band_rows(counts), RATES))
    if len(wire) != start + n_geo + n_attr:
        raise ValueError('scene burst length mismatch')
    geo = wire[start:start + n_geo]
    if template:
        unit = profile.receive(geo, counts, ranges, keep, blind=blind, noise_power=allocation.pilot_noise(wire),
                               repeat_level=repeat_level)
    elif local or centers:
        unit = profile.receive(geo, counts, ranges, keep)
    else:
        unit = base_profile.receive(geo, counts)
    if not np.isfinite(unit).all():
        raise ValueError('nonfinite received positions')
    exact = grid_digest(unit) == digest
    if not exact and not (diagnostic or allow_lossy_xyz):
        raise ValueError('scene withheld: unverified XYZ16')
    if exact:
        # Feed the verified grid itself to the spatial decoder, including coincident rows.
        unit = np.rint(unit * 65535) / 65535.
    attributes = unpack_attributes(wire[start + n_geo:], tiers)
    return Received(counts, tiers, bounds, gains, unit, attributes, exact, erasures, (start, n_geo, n_attr))


def noisy_control(clean, seed, snr, noiseless):
    return clean if noiseless else clean + complex_noise(clean.shape, seed, snr)
