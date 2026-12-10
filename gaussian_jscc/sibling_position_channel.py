"""A calibrated continuous phase JSCC for ordered roots and signed position details."""
from dataclasses import dataclass

import numpy as np

from .sibling_geometry import group_starts, join_centers, split_centers


# Complex symbols per coordinate in each band, from leaf pairs to coarse roots.
RATES = (2, 3, 3, 4, 5, 6, 7, 8, 8, 8, 12)
ROOT_PAGE = 128


def tree_sizes(counts):
    pieces = group_starts(counts)
    starts = np.concatenate(list(pieces.values()))
    lengths = np.concatenate([np.full(len(ids), w, np.int64) for w, ids in pieces.items()])
    lengths = lengths[np.argsort(starts)]
    pages = np.minimum(ROOT_PAGE, len(lengths) - np.arange(0, len(lengths), ROOT_PAGE))
    return lengths, pages


def _band_rows(lengths, depth):
    return [int(((lengths + (1 << j) - 1) // (1 << j) // 2).sum()) for j in range(depth)]


def band_rows(counts):
    groups, pages = tree_sizes(counts)
    return _band_rows(groups, 3) + _band_rows(pages, 7) + [len(pages)]


def analyze(unit, counts):
    groups, pages = tree_sizes(counts)
    roots, detail = split_centers(unit, groups, 8)
    coarse, higher = split_centers(roots, pages, ROOT_PAGE)
    return [2 * d for d in detail + higher] + [2 * coarse - 1]


def synthesize(bands, counts):
    groups, pages = tree_sizes(counts)
    roots = join_centers((bands[-1] + 1) * .5, [d * .5 for d in bands[3:-1]], pages, ROOT_PAGE)
    return join_centers(roots, [d * .5 for d in bands[:3]], groups, 8)


def _frequencies(k, ratio):
    # Repeat the coarse direction in the longer words before resolving phase wraps.
    powers = np.arange(k) if k < 4 else np.r_[0, np.arange(k - 1)]
    return 2.2 * ratio ** powers


def _encode(values, scale, f):
    u = np.arcsinh(values / scale) / np.arcsinh(1 / scale)
    return np.exp(1j * u[..., None] * f).astype(np.complex64)


def _decode(wire, scale, f):
    # All observations participate in the local phase fit. Conjugated inputs negate the result.
    repeats = 1 + int(len(f) >= 4)
    first = wire[..., :repeats].astype(np.complex128).sum(axis=-1)
    u = np.clip(np.angle(first) / f[0], -1., 1.)
    precision = np.abs(first) * f[0] ** 2
    for k in range(repeats, len(f)):
        item = wire[..., k]
        delta = np.angle(item * np.exp(-1j * f[k] * u))
        weight = np.abs(item) * f[k] ** 2
        precision += weight
        u = np.clip(u + weight / np.maximum(precision, 1e-15) * delta / f[k], -1., 1.)
    return scale * np.sinh(np.arcsinh(1 / scale) * u)


def complex_noise(shape, seed, snr):
    gen = np.random.default_rng(seed)
    iq = gen.standard_normal((*shape, 2), dtype=np.float32)
    return (iq * np.float32(np.sqrt(.5 * 10 ** (-snr / 10)))).view(np.complex64)[..., 0]


def _couple_noise(noise, counts, wire_ids, level):
    # Evaluation only. Match independent noise draws to the same physical subtree in both arms.
    groups, _ = tree_sizes(counts)
    starts = np.cumsum(groups) - groups
    width = 2 << level
    keys, flipped = [], []
    for j in range(0, 8, width):
        positions = starts[groups >= j + width] + j
        subtrees = wire_ids[positions[:, None] + np.arange(width)]
        left = subtrees[:, :width // 2].min(axis=1)
        right = subtrees[:, width // 2:].min(axis=1)
        keys.append(np.stack((positions, np.minimum(left, right)), axis=1))
        flipped.append(left > right)
    locations = np.concatenate(keys)
    order = np.argsort(locations[:, 0])
    keys = locations[order, 1]
    signs = np.concatenate(flipped)[order]
    paired = np.empty_like(noise)
    paired[np.argsort(keys)] = noise
    paired[signs] = paired[signs].conj()
    return paired


@dataclass(frozen=True)
class PositionProfile:
    scales: np.ndarray
    ratios: np.ndarray

    def __post_init__(self):
        if (self.scales.shape != (len(RATES), 3) or self.ratios.shape != (len(RATES),)
                or not np.isfinite(self.scales).all() or not np.isfinite(self.ratios).all()
                or (self.scales <= 0).any() or (self.ratios <= 1).any()):
            raise ValueError('invalid geometry channel profile')

    @classmethod
    def fit(cls, scene_bands, seed=42):
        """Fit companding scales and frequency ratios using independent 10 dB calibration draws."""
        rng = np.random.default_rng(seed)
        scales, ratios = [], []
        for j, k in enumerate(RATES):
            picks = []
            for scene in scene_bands:
                x = scene[j]
                if len(x):
                    picks.append(x[rng.choice(len(x), size=min(len(x), 2048), replace=False)])
            if not picks:
                raise ValueError('calibration scenes do not cover every geometry band')
            target = np.concatenate(picks)
            noise = complex_noise((*target.shape, k), seed + 113 * j, 10.)
            best_loss = np.inf
            for quantile in (.3, .6, .9):
                scale = np.maximum(np.quantile(np.abs(target), quantile, axis=0), 1e-5)
                for ratio in (2., 2.5, 3., 3.5):
                    f = _frequencies(k, ratio)
                    got = _decode(_encode(target, scale, f) + noise, scale, f)
                    error = np.linalg.norm(got - target, axis=1)
                    tail = max(1, len(error) // 100)
                    loss = np.mean(error ** 2) + np.mean(np.partition(error, -tail)[-tail:] ** 2)
                    if loss < best_loss:
                        best_loss, best_scale, best_ratio = loss, scale, ratio
            scales.append(best_scale)
            ratios.append(best_ratio)
        return cls(np.asarray(scales), np.asarray(ratios))

    def transmit(self, bands, counts, *, snr, seed, noiseless, paired_ids=None):
        signal = []
        for j, (data, k) in enumerate(zip(bands, RATES)):
            wave = _encode(data, self.scales[j], _frequencies(k, self.ratios[j]))
            if not noiseless:
                noise = complex_noise(wave.shape, seed + 113 * j, snr)
                if j < 3 and paired_ids is not None:
                    noise = _couple_noise(noise, counts, paired_ids, j)
                wave += noise
            signal.append(wave.ravel())
        return np.concatenate(signal)

    def receive(self, wave, counts):
        sizes = band_rows(counts)
        if wave.ndim != 1 or wave.dtype != np.complex64 or len(wave) != sum(3*n*k for n, k in zip(sizes, RATES)):
            raise ValueError('geometry waveform length mismatch')
        if not np.isfinite(wave).all():
            raise ValueError('nonfinite geometry waveform')
        offset, bands = 0, []
        for j, (n, k) in enumerate(zip(sizes, RATES)):
            end = offset + 3*n*k
            f = _frequencies(k, self.ratios[j])
            bands.append(_decode(wave[offset:end].reshape(n, 3, k), self.scales[j], f))
            offset = end
        return synthesize(bands, counts)
