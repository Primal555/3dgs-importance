"""A single fine-position waveform policy calibrated across complex AWGN levels."""
import hashlib
from dataclasses import dataclass

import numpy as np

from .sibling_local_positions import GRID
from .sibling_position_channel import _decode, _encode, _frequencies, complex_noise


PHASE_GRID = np.linspace(-1., 1., 193)
MAGNITUDES = np.linspace(0., 1., 65)


def magnitude(x, alpha):
    return np.arcsinh(np.abs(x) / alpha) / np.arcsinh(1 / alpha)


def _posterior(wave, alpha, tones, prior, noise_power):
    """Posterior mean in displacement space under independent complex AWGN."""
    code = np.exp(1j * PHASE_GRID[:, None] * tones).astype(np.complex64)
    dictionary = np.ascontiguousarray(code).view(np.float32).T
    values = (alpha * np.sinh(np.arcsinh(1 / alpha) * PHASE_GRID)).astype(np.float32)
    log_prior = np.log(prior).astype(np.float32)
    out = np.empty(len(wave), np.float32)
    for i in range(0, len(wave), 2048):
        sample = np.ascontiguousarray(wave[i:i+2048], dtype=np.complex64).view(np.float32)
        logits = (sample @ dictionary) * np.float32(2 / noise_power) + log_prior
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        out[i:i+len(sample)] = (weights @ values) / weights.sum(axis=1)
    return out


def fixed_rewards(local, seed):
    rewards = []
    for level in (1, 2):
        alpha = local.alpha[level]
        f = _frequencies(3, local.ratios[level])
        x = alpha * np.sinh(MAGNITUDES * np.arcsinh(1/alpha))
        signal = _encode(x, alpha, f)[:, None, :]
        w = signal + complex_noise((len(x), 512, 3), seed+level, 10.)
        e2 = (_decode(w[..., :2], alpha, f[:2]) - x[:, None])**2
        e3 = (_decode(w, alpha, f) - x[:, None])**2
        rewards.append((e2-e3).mean(axis=1))
    return np.asarray(rewards)


@dataclass
class BlindPhase:
    thresholds: np.ndarray
    priors: np.ndarray
    repeat: np.ndarray
    rewards: np.ndarray

    def __post_init__(self):
        if (self.thresholds.shape != (2,) or self.priors.shape != (2, 2, len(PHASE_GRID))
                or self.repeat.shape != (2, 2) or self.rewards.shape != (2, 2, len(MAGNITUDES))
                or not np.isfinite(self.priors).all() or np.any(self.priors <= 0)
                or not np.allclose(self.priors.sum(-1), 1.) or not np.isfinite(self.rewards).all()
                or not np.isfinite(self.thresholds).all() or self.repeat.dtype != np.bool_):
            raise ValueError('invalid shared blind phase calibration')

    def fingerprint(self):
        arrays = (self.thresholds, self.priors, self.repeat)
        return hashlib.sha256(b'SBP1'+b''.join(a.astype('<f8').tobytes() for a in arrays)).digest()

    def classes(self, level, bound):
        return (np.rint(np.log2(bound * GRID)) > self.thresholds[level-1]).astype(np.intp)

    def repeat_mask(self, level, bound):
        return self.repeat[level-1, self.classes(level, bound)]

    def decode(self, level, wave, last, bound, noise_power, local):
        if noise_power is None or not np.isfinite(noise_power) or noise_power < 0:
            raise ValueError('the receiver needs a measured noise power')
        alpha = local.alpha[level]
        f = _frequencies(3, local.ratios[level])
        cls = self.classes(level, bound)
        out = np.empty(len(last))
        for j in (0, 1):
            for third in (False, True):
                mask = (cls == j) & (last == third)
                if not mask.any():
                    continue
                tones = f.copy() if third else f[:2]
                obs = wave[mask, :len(tones)]
                repeated = third and self.repeat[level-1, j]
                if repeated:
                    tones[2] = tones[0]
                if noise_power == 0.:
                    if repeated:
                        obs = np.stack((obs[:, 0]+obs[:, 2], obs[:, 1]), axis=1)
                        tones = f[:2]
                    value = _decode(obs, alpha, tones)
                else:
                    value = _posterior(obs, alpha, tones, self.priors[level-1, j], noise_power)
                out[mask] = value
        return out


def fit_blind(local, bands, counts, ranges, seed):
    """Fit priors and choose the third observation without observing a test SNR or realization."""
    rng = np.random.default_rng(seed)
    snrs = 5 + (np.arange(16) + rng.random(16)) * (10/16)
    thresholds, priors, repeat, rewards, scores = [], [], [], [], []
    for level in (1, 2):
        alpha = local.alpha[level]
        f = _frequencies(3, local.ratios[level])
        bound, tail = ranges.fields(counts, level)
        exp = np.rint(np.log2(bound[~tail] * GRID))
        threshold = np.median(exp)
        thresholds.append(threshold)
        u = np.arcsinh((bands[level][~tail]/bound[~tail])/alpha)/np.arcsinh(1/alpha)
        level_priors, level_modes, level_rewards = [], [], []
        x = alpha * np.sinh(MAGNITUDES * np.arcsinh(1/alpha))
        for cls in (0, 1):
            values = u[(exp > threshold) == cls]
            if not len(values):
                values = u
            index = np.clip(np.rint((values+1)*.5*(len(PHASE_GRID)-1)).astype(int), 0, len(PHASE_GRID)-1)
            h = np.bincount(index, minlength=len(PHASE_GRID)).astype(float)
            h = (h+h[::-1])*.5 + .5
            prior = h/h.sum()
            level_priors.append(prior)
            bins = np.clip(np.rint(np.abs(values)*(len(x)-1)).astype(int), 0, len(x)-1)
            weights = np.bincount(bins, minlength=len(x))
            weights = weights/weights.sum()
            delta = np.zeros((2, len(x)))
            relative = np.zeros(2)
            for trial, snr in enumerate(snrs):
                noise = complex_noise((len(x), 96, 3), seed+1000*level+trial, snr)
                w = _encode(x, alpha, f)[:, None, :]+noise
                power = 10**(-snr/10)
                def error(samples, tones):
                    pred = _posterior(samples.reshape(-1,len(tones)), alpha, tones, prior, power)
                    return ((pred.reshape(len(x),-1)-x[:,None])**2).mean(axis=1)
                basic = error(w[..., :2], f[:2])
                fine = error(w, f)
                w[..., 2] = _encode(x, alpha, f[:1]) + noise[..., 2]
                coarse = error(w, f[[0,1,0]])
                improvement = basic - np.stack((fine, coarse))
                delta += improvement
                relative += (improvement @ weights) / max(weights @ basic, 1e-12)
            delta /= len(snrs)
            gains = relative / len(snrs)
            mode = int(np.argmax(gains))
            level_modes.append(bool(mode))
            level_rewards.append(delta[mode])
            scores.append(dict(level=level, range_class=cls, samples=len(values), fine_gain=float(gains[0]),
                               repeat_gain=float(gains[1]), selected='repeat' if mode else 'fine'))
        priors.append(level_priors)
        repeat.append(level_modes)
        rewards.append(level_rewards)
    policy = BlindPhase(np.asarray(thresholds), np.asarray(priors), np.asarray(repeat), np.asarray(rewards))
    return policy, dict(calibration_snr_db=snrs.tolist(), classes=scores)
