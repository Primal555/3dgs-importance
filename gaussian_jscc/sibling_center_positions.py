"""In-band protection of sibling-group centers at the previous delivery budget."""
import hashlib
import struct
import zlib
from dataclasses import dataclass

import numpy as np

from .sibling_control import control_uses
from .sibling_local_positions import FINE, GRID, HEADER as FINE_HEADER, LocalProfile, LocalRanges, _exponents, schedule
from .sibling_position_channel import RATES, _encode, band_rows, complex_noise, synthesize


MAGIC = b'SGC2'
HEADER = struct.Struct('<4sQII32s')
BUCKET = 32
TAU = 2 * np.pi


@dataclass
class CenterRanges:
    fine: LocalRanges
    exponents: list

    @classmethod
    def from_source(cls, bands, counts):
        rows = band_rows(counts)
        if (len(bands) != len(rows) or any(v.shape != (n, 3) or not np.isfinite(v).all()
                                           or (abs(v) > 1+1e-12).any() for v, n in zip(bands[FINE:], rows[FINE:]))):
            raise ValueError('invalid source center bands')
        fine = LocalRanges.from_source(bands, counts, split=True)
        exponents = []
        for values in bands[FINE:-1]:
            starts = np.arange(0, len(values), BUCKET)
            maximum = np.maximum.reduceat(abs(values), starts, axis=0) if len(starts) else np.empty((0, 3))
            exponents.append(_exponents(maximum * GRID))
        return cls(fine, exponents)

    def bound(self, level, rows):
        if level == len(RATES)-1:
            return np.ones((rows, 3))  # Absolute page center already lies in [-1, 1].
        return np.repeat(np.exp2(self.exponents[level-FINE].astype(float)), BUCKET, axis=0)[:rows] / GRID

    def serialize(self):
        return zlib.compress(b''.join(x.tobytes() for x in self.exponents), 9)

    @classmethod
    def parse(cls, fine_bytes, center_bytes, counts):
        fine = LocalRanges.parse(fine_bytes, counts, True)
        sizes = [(n + BUCKET - 1) // BUCKET for n in band_rows(counts)[FINE:-1]]
        length = 3 * sum(sizes)
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(center_bytes, length + 1)
        except zlib.error as exc:
            raise ValueError('damaged center ranges') from exc
        if len(raw) != length or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError('incorrect center range length')
        values = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        if (values > 16).any():
            raise ValueError('center range exceeds XYZ16')
        return cls(fine, np.split(values, np.cumsum(sizes)[:-1]))


def pack_directory(directory, ranges, profile, cap):
    fine = ranges.fine.serialize()
    header = HEADER.pack(MAGIC, cap, len(directory), len(fine), profile.fingerprint())
    return header + directory + fine + ranges.serialize(), len(fine)


def unpack_directory(payload, profile):
    if len(payload) < HEADER.size:
        raise ValueError('incomplete center geometry header')
    magic, cap, n, m, digest = HEADER.unpack_from(payload)
    middle, end = HEADER.size + n, HEADER.size + n + m
    if (magic != MAGIC or end > len(payload) or not isinstance(profile, CenterProfile)
            or digest != profile.fingerprint()):
        raise ValueError('invalid center header or shared profile')
    return payload[HEADER.size:middle], payload[middle:end], payload[end:], cap


def center_schedule(ranges, counts, cap, directory_bytes, fine_bytes, control_length, attributes):
    """Preserve every fine slot. Pay the new control overhead from center observations only."""
    old_control = control_uses(FINE_HEADER.size + directory_bytes + fine_bytes)
    fine_keep, old_xyz = schedule(ranges.fine, counts, cap - old_control - attributes)
    keep = [np.ones((n, 3), dtype=bool) for n in band_rows(counts)[FINE:]]
    drop = max(0, control_length + attributes + old_xyz - cap)
    # Leave the most numerous, shortest center words and the absolute page roots intact first.
    remaining = drop
    for masks in (keep[1:-1], keep[:1]):
        total = sum(mask.size for mask in masks)
        take = min(total, remaining)
        if not take:
            continue
        slots = (np.arange(take, dtype=np.int64) * total + total // 2) // take
        start = 0
        for mask in masks:
            local = slots[(slots >= start) & (slots < start + mask.size)] - start
            mask.flat[local] = False
            start += mask.size
        remaining -= take
    if remaining:
        raise ValueError('budget cannot protect centers without altering fine geometry')
    return fine_keep, keep, old_xyz - drop


def _tones(k, ratio):
    # Noninteger spacing lets later observations distinguish adjacent phase turns.
    return 2.2 * ratio ** np.arange(k)


def _fit_phase(wave, f):
    """Shortlist competing phase turns and score each against all observations in complex AWGN."""
    shape = wave.shape[:-1]
    flat = wave.reshape(-1, len(f))
    output = np.empty(len(flat))
    for start in range(0, len(flat), 2048):
        block = flat[start:start+2048].astype(np.complex128)
        angle, amplitude = np.angle(block), np.abs(block)
        precision = np.maximum(np.cumsum(amplitude * f**2, axis=1), 1e-15)
        u = np.clip(angle[:, :1] / f[0], -1., 1.)
        for j in range(1, len(f)):
            phi = angle[:, j:j+1]
            nearest = np.rint((f[j] * u - phi) / TAU).astype(np.int64)
            turns = (nearest[:, :, None] + np.arange(-1, 2)).reshape(len(block), -1)
            # The two outer turns represent the constrained solutions at either endpoint.
            lo = np.floor((-f[j] - phi) / TAU).astype(np.int64)
            hi = np.ceil((f[j] - phi) / TAU).astype(np.int64)
            turns = np.sort(np.clip(turns, lo, hi), axis=1)
            candidate = np.clip((phi + TAU * turns) / f[j], -1., 1.)
            shift = np.zeros_like(candidate)
            for i in range(j+1):
                residual = (angle[:, i:i+1] - f[i] * candidate + np.pi) % TAU - np.pi
                shift += amplitude[:, i:i+1] * f[i] * residual
            candidate = np.clip(candidate + shift / precision[:, j:j+1], -1., 1.)
            scores = np.zeros_like(candidate)
            for i in range(j+1):
                scores += amplitude[:, i:i+1] * np.cos(angle[:, i:i+1] - f[i] * candidate)
            scores[:, 1:] = np.where(turns[:, 1:] == turns[:, :-1], -np.inf, scores[:, 1:])
            width = 1 if j == len(f)-1 else min(4, scores.shape[1])
            selected = np.argsort(-scores, axis=1)[:, :width]
            # Fill spare beam slots with the best valid turn when the domain is narrow.
            selected = np.where(np.isfinite(np.take_along_axis(scores, selected, axis=1)), selected, selected[:, :1])
            u = np.take_along_axis(candidate, selected, axis=1)
        output[start:start+len(block)] = u[:, 0]
    return output.reshape(shape)


def decode_center_phases(wave, alpha, f):
    return alpha * np.sinh(np.arcsinh(1 / alpha) * _fit_phase(wave, f))


@dataclass
class CenterProfile:
    local: LocalProfile
    alpha: np.ndarray
    ratios: np.ndarray

    def __post_init__(self):
        shape = (len(RATES) - FINE,)
        if (self.alpha.shape != shape or self.ratios.shape != shape or not np.isfinite(self.alpha).all()
                or not np.isfinite(self.ratios).all() or (self.alpha <= 0).any() or (self.ratios <= 1).any()):
            raise ValueError('invalid shared center profile')

    def fingerprint(self):
        return hashlib.sha256(MAGIC + self.local.fingerprint() + self.alpha.astype('<f8').tobytes()
                              + self.ratios.astype('<f8').tobytes()).digest()

    @classmethod
    def fit(cls, local, bands, counts, span, seed):
        """Choose scales and tone spacing on a separate calibration scene with fixed paired noise."""
        ranges = CenterRanges.from_source(bands, counts)
        rng = np.random.default_rng(seed)
        alphas, ratios = [], []
        for level in range(FINE, len(RATES)):
            values = bands[level]
            if not len(values):
                raise ValueError('calibration requires every center band')
            bound = ranges.bound(level, len(values))
            rows = rng.choice(len(values), size=min(len(values), 768), replace=False)
            x = values[rows] / bound[rows]
            world = bound[rows] * span
            # In the small-noise regime the squared inverse-compander slope gives position MSE.
            def slope_error(a):
                return np.mean(world**2 * (a*a + x*x)) * np.arcsinh(1/a)**2
            alpha = min((.03125, .0625, .125, .25, .5, 1., 4.), key=slope_error)
            k = RATES[level]
            noise = complex_noise((*x.shape, k), seed+113*level, 10.)
            best = float('inf')
            for ratio in (2.2, 2.6, 3.1):
                f = _tones(k, ratio)
                got = decode_center_phases(_encode(x, alpha, f) + noise, alpha, f)
                error = np.sum(((got-x)*world)**2, axis=1)
                tail = max(1, len(error)//100)
                loss = error.mean() + np.partition(error, -tail)[-tail:].mean()
                if loss < best:
                    best, chosen = loss, ratio
            alphas.append(alpha)
            ratios.append(chosen)
        return cls(local, np.array(alphas), np.array(ratios))

    def transmit(self, bands, counts, ranges, keep, *, snr, seed, noiseless, paired_ids=None,
                 blind=None, repeat_level=None):
        fine, center = keep
        sections = [self.local.transmit_fine(bands, counts, ranges.fine, fine, snr=snr, seed=seed,
                                             noiseless=noiseless, paired_ids=paired_ids, blind=blind)]
        for i, (values, last) in enumerate(zip(bands[FINE:], center)):
            level = FINE + i
            bound = ranges.bound(level, len(values))
            if (abs(values) > bound + 1e-12).any():
                raise ValueError('center range clips displacement')
            f = _tones(RATES[level], self.ratios[i])
            wave = _encode(values / bound, self.alpha[i], f)
            if level == repeat_level:
                coarse = wave[..., 0].copy()
                if not noiseless:
                    coarse += complex_noise(coarse.shape, seed + 1085700 + 7411 * level, snr)
            if not noiseless:
                wave += complex_noise(wave.shape, seed+113*level, snr)
            sections.extend((wave[..., :-1].ravel(), wave[..., -1][last]))
            if level == repeat_level:
                sections.append(coarse.ravel())
        return np.concatenate(sections)

    def receive(self, wire, counts, ranges, keep, *, blind=None, noise_power=None, repeat_level=None):
        fine, center = keep
        bands, offset = self.local.receive_fine(wire, counts, ranges.fine, fine,
                                                blind=blind, noise_power=noise_power)
        for i, last in enumerate(center):
            level = FINE + i
            n, k = len(last), RATES[level]
            f = _tones(k, self.ratios[i])
            middle = offset + n*3*(k-1)
            end = middle + int(last.sum())
            wave = np.zeros((n, 3, k), dtype=np.complex64)
            wave[..., :-1] = wire[offset:middle].reshape(n, 3, k-1)
            wave[..., -1][last] = wire[middle:end]
            if level == repeat_level:
                wave[..., 0] += wire[end:end+n*3].reshape(n, 3)
                end += n*3
            decoded = np.empty((n, 3))
            decoded[last] = decode_center_phases(wave[last], self.alpha[i], f)
            decoded[~last] = decode_center_phases(wave[~last, :-1], self.alpha[i], f[:-1])
            bands.append(decoded * ranges.bound(level, n))
            offset = end
        if offset != len(wire):
            raise ValueError('incorrect center waveform length')
        return synthesize(bands, counts)
