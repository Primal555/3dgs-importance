"""Continuous source-to-phase links for geometry, its ranges, and the attribute decoder's RMS gains."""
from dataclasses import dataclass

import numpy as np

from .sibling_center_positions import BUCKET, _fit_phase, _tones, decode_center_phases
from .sibling_position_channel import RATES, _couple_noise, _decode, _encode, _frequencies, band_rows, complex_noise, synthesize


WORLD_FREQ = 2.2 * 2.**np.arange(18)
RANGE_FREQ = 2.2 * 2.**np.arange(5)
WORLD_COPIES = 8


def observed(clean, seed, snr):
    return clean if snr is None else clean + complex_noise(clean.shape, seed, snr)


def phase(x, frequencies):
    return np.exp(1j*np.asarray(x)[..., None]*frequencies).astype(np.complex64)


def send_world(bounds, seed, snr):
    x = np.r_[bounds[:3]/32., np.log2(bounds[3:])/8.]
    clean = phase(2/np.pi*np.arctan(x), WORLD_FREQ)
    return np.stack([observed(clean, seed+1009*j, snr) for j in range(WORLD_COPIES)]).ravel()


def read_world(wire):
    summed = wire.reshape(WORLD_COPIES, 6, -1).sum(0)
    u = _fit_phase(summed, WORLD_FREQ)
    x = np.tan(np.pi/2*u)
    if np.any(abs(u) >= 1.) or np.any(abs(8*x[3:]) > 100.):
        raise ValueError('unresolved world coordinate frame')
    return np.r_[32*x[:3], 2.**(8*x[3:])].astype(np.float32)


def range_runs(counts, level, n):
    if level < 3:
        lengths = counts // (2 << level)
        return lengths[lengths > 0]
    return np.minimum(BUCKET, n-np.arange(0, n, BUCKET))


def send_geometry(profile, bands, counts, seed, snr, repeat, *, paired_ids=None, range_encoder=None):
    wire = []
    ledger = dict(range=0, position=0, center_repeat=0)
    for level, values in enumerate(bands):
        base_seed = seed + 12907*level
        bound = 1.
        if level < len(RATES)-1:
            lengths = range_runs(counts, level, len(values))
            starts = np.cumsum(lengths)-lengths
            peaks = np.maximum.reduceat(abs(values), starts, axis=0) if len(starts) else np.empty((0, 3))
            logs = np.log2(np.maximum(1., peaks*65535))
            clean_ranges = (phase(logs/8.-1., RANGE_FREQ) if level < 3 or range_encoder is None
                            else range_encoder(level, lengths, logs))
            if clean_ranges.shape != (len(lengths), 3, len(RANGE_FREQ)) or clean_ranges.dtype != np.complex64:
                raise ValueError('range payload length or IQ format mismatch')
            ranges = observed(clean_ranges, base_seed+673, snr)
            wire.append(ranges.ravel())
            ledger['range'] += ranges.size
            bound = np.repeat(np.exp2(logs)/65535., lengths, axis=0)
        if level < 3:
            f, alpha = _frequencies(RATES[level], profile.local.ratios[level]), profile.local.alpha[level]
        else:
            f, alpha = _tones(RATES[level], profile.ratios[level-3]), profile.alpha[level-3]
        clean = _encode(values/bound, alpha, f)
        if level == 0 and paired_ids is not None and snr is not None:
            noise = complex_noise(clean.shape, base_seed, snr)
            received = clean + _couple_noise(noise, counts, paired_ids, 0)
        else:
            received = observed(clean, base_seed, snr)
        wire.append(received.ravel())
        ledger['position'] += clean.size
        if level == repeat:
            wire.append(observed(clean[..., 0], base_seed+1763, snr).ravel())
            ledger['center_repeat'] += values.size
    return np.concatenate(wire), ledger


def read_geometry(wire, start, profile, counts, repeat, *, range_decoder=None, pilot=None):
    bands = []
    offset = start
    for level, n in enumerate(band_rows(counts)):
        bound = 1.
        if level < len(RATES)-1:
            lengths = range_runs(counts, level, n)
            end = offset + 3*len(lengths)*len(RANGE_FREQ)
            ranges = wire[offset:end].reshape(len(lengths), 3, len(RANGE_FREQ))
            if level < 3 or range_decoder is None:
                logs = (_fit_phase(ranges, RANGE_FREQ)+1.)*8.
            else:
                logs = range_decoder(level, lengths, ranges, pilot)
                if logs.shape != (len(lengths), 3) or not np.isfinite(logs).all():
                    raise ValueError('invalid received ranges')
            bound = np.repeat(np.exp2(logs)/65535., lengths, axis=0)
            offset = end
        k = RATES[level]
        end = offset + 3*n*k
        data = wire[offset:end].reshape(n, 3, k)
        offset = end
        if level == repeat:
            data = data.copy()
            data[..., 0] += wire[offset:offset+3*n].reshape(n, 3)
            offset += 3*n
        if level < 3:
            f = _frequencies(k, profile.local.ratios[level])
            values = _decode(data, profile.local.alpha[level], f)
        else:
            f = _tones(k, profile.ratios[level-3])
            values = decode_center_phases(data, profile.alpha[level-3], f)
        bands.append(bound*values)
    return synthesize(bands, counts), offset


@dataclass
class GainCodec:
    center: np.ndarray
    spread: np.ndarray

    @classmethod
    def fit(cls, gains, levels):
        med, scale = [], []
        for k in range(3):
            x = np.log2(gains[levels > k, k].astype(float))
            if len(x) < 16 or not np.isfinite(x).all():
                raise ValueError('insufficient gain calibration blocks')
            mid = np.median(x)
            med.append(mid)
            scale.append(max(.08, 1.4826*np.median(abs(x-mid))))
        return cls(np.array(med), np.array(scale))

    def symbols(self, logs, k):
        u = (2/np.pi)*np.arctan((logs-self.center[k])/self.spread[k])
        return np.exp(2.7j*u).astype(np.complex64)

    def estimate(self, samples, k, noise_power):
        """Posterior mean log-gain under a scene-calibrated Student prior and independent complex AWGN."""
        avg = samples.mean(1)
        if noise_power < 1e-10:
            u = np.clip(np.angle(avg).astype(float)/2.7, -.999999, .999999)
            return np.clip(self.center[k]+self.spread[k]*np.tan(np.pi*u/2), -24, 16)
        # Integrate uniformly in phase; the Jacobian converts the log-gain prior to phase density.
        u = np.linspace(-.998, .998, 1025)
        t = np.tan(np.pi*u/2)
        x = self.center[k] + self.spread[k]*t
        allowed = (x >= -24) & (x <= np.log2(65504))
        x, t, u = x[allowed], t[allowed], u[allowed]
        prior = -2.5*np.log1p(t*t/4) + np.log1p(t*t)
        const = np.exp(-2.7j*u)
        result = np.empty(len(samples))
        for first in range(0, len(result), 256):
            a = avg[first:first+256, None]
            p = prior + (2*samples.shape[1]/noise_power)*(a*const).real
            p = np.exp(p - p.max(axis=1, keepdims=True))
            result[first:first+len(a)] = (p*x).sum(1)/p.sum(1)
        return result
