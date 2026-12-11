"""Bound fine XYZ details by their transmitted local range inside each original Morton block."""
import hashlib
import struct
import zlib
from dataclasses import dataclass

import numpy as np

from .sibling_position_channel import (RATES, PositionProfile, _couple_noise, _decode, _encode,
                                       _frequencies, band_rows, complex_noise, synthesize)


MAGIC = b'SGL1'
HEADER = struct.Struct('<4sBQI32s')
GRID = 65535
FINE = 3
TAIL_QUANTILE = .95


def _runs(counts, level):
    # Binary tails inside an original block yield exactly floor(live / width) details.
    sizes = np.asarray(counts) // (2 << level)
    return sizes[sizes > 0]


def _exponents(magnitude):
    # Dyadic means on XYZ16 are exact grid fractions up to floating point roundoff.
    return np.ceil(np.log2(np.maximum(1., magnitude - 1e-8))).astype(np.uint8)


@dataclass
class LocalRanges:
    scales: list
    increments: list
    split: bool

    @classmethod
    def from_source(cls, bands, counts, *, split):
        scales, increments = [], []
        for level, data in enumerate(bands[:FINE]):
            sizes = _runs(counts, level)
            if data.shape != (int(sizes.sum()), 3) or not np.isfinite(data).all() or (abs(data) > 1+1e-12).any():
                raise ValueError('invalid fine geometry for local ranges')
            starts = np.cumsum(sizes) - sizes
            grid = abs(data) * GRID
            if not len(sizes):
                bound = np.empty((0, 3))
            elif split:
                bound = np.array([np.quantile(grid[i:i+n], TAIL_QUANTILE, axis=0) for i, n in zip(starts, sizes)])
            else:
                bound = np.maximum.reduceat(grid, starts, axis=0)
            exps = _exponents(bound)
            delta = np.maximum(_exponents(grid).astype(np.int16) - np.repeat(exps, sizes, axis=0), 0)
            scales.append(exps)
            increments.append(delta.astype(np.uint8))
        return cls(scales, increments, split)

    def fields(self, counts, level):
        base = np.repeat(self.scales[level], _runs(counts, level), axis=0)
        extra = self.increments[level]
        return np.exp2((base + extra).astype(float)) / GRID, extra != 0

    def serialize(self):
        values = self.scales + (self.increments if self.split else [])
        return zlib.compress(b''.join(v.tobytes() for v in values), 9)

    @classmethod
    def parse(cls, compressed, counts, split):
        runs = [_runs(counts, level) for level in range(FINE)]
        sizes = [len(r) for r in runs]
        if split:
            sizes += [int(r.sum()) for r in runs]
        length = 3 * sum(sizes)
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(compressed, length + 1)
        except zlib.error as exc:
            raise ValueError('damaged fine-geometry ranges') from exc
        if len(raw) != length or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError('incorrect fine-geometry range section')
        parts = np.split(np.frombuffer(raw, np.uint8).reshape(-1, 3), np.cumsum(sizes)[:-1])
        scales = parts[:FINE]
        delta = parts[FINE:] if split else [np.zeros((int(r.sum()), 3), np.uint8) for r in runs]
        for s, d, r in zip(scales, delta, runs):
            if (s > 16).any() or (d > 16).any() or (np.repeat(s, r, axis=0) + d > 16).any():
                raise ValueError('local exponent exceeds XYZ16 range')
        return cls(scales, delta, bool(split))


def schedule(ranges, counts, available):
    """Pay for metadata and long-component repeats out of optional third observations.

    Spread omitted observations evenly among ordinary components of levels 2 and 3.
    This policy is reproducible from received descriptors alone.
    """
    tails = [p != 0 for p in ranges.increments]
    n = sum(3 * rows * k for rows, k in zip(band_rows(counts), RATES))
    maximum = n + sum(int(mask.sum()) for mask in tails)
    drop = max(0, maximum - available)
    keep = [np.ones_like(mask, dtype=bool) for mask in tails]
    eligible = [np.flatnonzero(~mask) for mask in tails[1:]]
    whole = sum(len(x) for x in eligible)
    if drop > whole:
        raise ValueError('budget below minimum for the protected local geometry')
    if drop:
        chosen = (np.arange(drop, dtype=np.int64) * whole + whole // 2) // drop
        start = 0
        for mask, options in zip(keep[1:], eligible):
            here = chosen[(chosen >= start) & (chosen < start + len(options))] - start
            mask.flat[options[here]] = False
            start += len(options)
    return keep, maximum - drop


@dataclass
class LocalProfile:
    base: PositionProfile
    alpha: np.ndarray
    ratios: np.ndarray

    def __post_init__(self):
        if (self.alpha.shape != (FINE,) or self.ratios.shape != (FINE,)
                or not np.isfinite(self.alpha).all() or not np.isfinite(self.ratios).all()
                or (self.alpha <= 0).any() or (self.ratios <= 1).any()):
            raise ValueError('invalid shared fine-geometry profile')

    def fingerprint(self):
        arrays = (self.base.scales, self.base.ratios, self.alpha, self.ratios)
        return hashlib.sha256(MAGIC + b''.join(x.astype('<f8').tobytes() for x in arrays)).digest()

    @classmethod
    def fit(cls, base, bands, counts, span, seed):
        """Calibrate one shared phase map on the two operating ranges of a separate scene."""
        plans = [LocalRanges.from_source(bands, counts, split=split) for split in (False, True)]
        rng = np.random.default_rng(seed)
        alpha, ratios = [], []
        for level in range(FINE):
            data = bands[level]
            if not len(data):
                raise ValueError('calibration requires all three fine bands')
            ids = rng.choice(len(data), size=min(12288, len(data)), replace=False)
            bound = np.concatenate([plan.fields(counts, level)[0][ids] for plan in plans])
            values = np.tile(data[ids], (2, 1))
            world = values * span
            squared_length = (world ** 2).sum(axis=1)
            unit = values / bound
            noise = complex_noise((*values.shape, RATES[level]), seed + 193 * (level+1), 10.)
            best = float('inf')
            for a in (.0625, .125, .25, .5, 1.):
                for ratio in (1.75, 2., 2.25, 2.5, 3.):
                    f = _frequencies(RATES[level], ratio)
                    wave = _encode(unit, a, f) + noise
                    prediction = _decode(wave, a, f) * bound
                    error = (((prediction - values) * span) ** 2).sum(axis=1)
                    # Give dense short vectors and rare large errors both a voice.
                    relative = error / np.maximum(squared_length, np.mean((span / GRID) ** 2))
                    loss = error.mean() / max(squared_length.mean(), 1e-18) + np.minimum(relative, 4).mean()
                    if loss < best:
                        best, selected_alpha, selected_ratio = loss, a, ratio
            alpha.append(selected_alpha)
            ratios.append(selected_ratio)
        return cls(base, np.asarray(alpha), np.asarray(ratios))

    def transmit_fine(self, bands, counts, ranges, keep, *, snr, seed, noiseless, paired_ids=None,
                      blind=None):
        sections = []
        for level, (values, k) in enumerate(zip(bands[:FINE], RATES)):
            bound, tail = ranges.fields(counts, level)
            if (abs(values) > bound + 1e-12).any():
                raise ValueError('transmitted range would clip a source position')
            f = _frequencies(k, self.ratios[level])
            clean = _encode(values / bound, self.alpha[level], f)
            if blind is not None and level > 0:
                coarse = blind.repeat_mask(level, bound) & ~tail
                clean[..., -1][coarse] = clean[..., 0][coarse]
            wave = clean
            if not noiseless:
                noise = complex_noise(clean.shape, seed + 113 * level, snr)
                if paired_ids is not None:
                    noise = _couple_noise(noise, counts, paired_ids, level)
                wave = clean + noise
            sections.extend((wave[..., :-1].ravel(), wave[..., -1][keep[level]]))
            if tail.any():
                repeat = clean[..., 0]
                if not noiseless:
                    extra = complex_noise((*values.shape, 1), seed + 700001 + 113 * level, snr)
                    if paired_ids is not None:
                        extra = _couple_noise(extra, counts, paired_ids, level)
                    repeat = repeat + extra[..., 0]
                sections.append(repeat[tail])
        return np.concatenate(sections)

    def transmit(self, bands, counts, ranges, keep, *, snr, seed, noiseless, paired_ids=None):
        fine = self.transmit_fine(bands, counts, ranges, keep, snr=snr, seed=seed,
                                  noiseless=noiseless, paired_ids=paired_ids)
        sections = [fine]
        for level in range(FINE, len(RATES)):
            f = _frequencies(RATES[level], self.base.ratios[level])
            wave = _encode(bands[level], self.base.scales[level], f)
            if not noiseless:
                wave += complex_noise(wave.shape, seed + 113 * level, snr)
            sections.append(wave.ravel())
        return np.concatenate(sections)

    def receive_fine(self, wire, counts, ranges, keep, *, blind=None, noise_power=None):
        if wire.ndim != 1 or wire.dtype != np.complex64 or not np.isfinite(wire).all():
            raise ValueError('invalid local geometry waveform')
        bands, offset = [], 0
        for level, (n, k) in enumerate(zip(band_rows(counts)[:FINE], RATES)):
            bound, tail = ranges.fields(counts, level)
            last = keep[level]
            prefix_end = offset + n * 3 * (k-1)
            last_end = prefix_end + int(last.sum())
            end = last_end + int(tail.sum())
            symbols = np.zeros((n, 3, k), np.complex64)
            symbols[..., :-1] = wire[offset:prefix_end].reshape(n, 3, k-1)
            symbols[..., -1][last] = wire[prefix_end:last_end]
            symbols[..., 0][tail] += wire[last_end:end]
            f = _frequencies(k, self.ratios[level])
            decoded = np.empty((n, 3))
            decoded[last] = _decode(symbols[last], self.alpha[level], f)
            decoded[~last] = _decode(symbols[~last, :-1], self.alpha[level], f[:-1])
            if blind is not None and level > 0:
                ordinary = ~tail
                decoded[ordinary] = blind.decode(level, symbols[ordinary], last[ordinary],
                                                 bound[ordinary], noise_power, self)
            bands.append(decoded * bound)
            offset = end
        return bands, offset

    def receive(self, wire, counts, ranges, keep, *, center_decoder=_decode):
        bands, offset = self.receive_fine(wire, counts, ranges, keep)
        for level, n in enumerate(band_rows(counts)[FINE:], FINE):
            k = RATES[level]
            end = offset + n * 3 * k
            f = _frequencies(k, self.base.ratios[level])
            bands.append(center_decoder(wire[offset:end].reshape(n, 3, k), self.base.scales[level], f))
            offset = end
        if offset != len(wire):
            raise ValueError('incorrect local geometry length')
        return synthesize(bands, counts)


def wrap_directory(directory, ranges, profile, budget):
    data = HEADER.pack(MAGIC, int(ranges.split), budget, len(directory), profile.fingerprint())
    return data + directory + ranges.serialize()


def unwrap_directory(payload, profile):
    if len(payload) < HEADER.size:
        raise ValueError('incomplete local geometry header')
    magic, mode, budget, n, digest = HEADER.unpack_from(payload)
    end = HEADER.size + n
    if (magic != MAGIC or mode not in (0, 1) or end > len(payload)
            or not isinstance(profile, LocalProfile) or digest != profile.fingerprint()):
        raise ValueError('invalid local geometry header or shared profile')
    return payload[HEADER.size:end], payload[end:], bool(mode), budget
