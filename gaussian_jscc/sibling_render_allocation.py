"""Four public within-block densities for render-sensitive position delivery."""
import hashlib

import numpy as np

from .sibling_blind_phase import MAGNITUDES, magnitude
from .sibling_center_positions import HEADER, MAGIC as CENTER_MAGIC, center_schedule, pack_directory, unpack_directory
from .sibling_control import SYNC, control_uses
from .sibling_geometry import _pack, _unpack
from .sibling_position_channel import tree_sizes


FIXED, BLIND = b'SGR1', b'SGB1'


def _identity(profile, blind):
    return hashlib.sha256((BLIND if blind else FIXED) + profile.fingerprint()
                          + (blind.fingerprint() if blind else b'')).digest()


def directory(base, ranges, profile, cap, choices, blind=None):
    choices = np.asarray(choices)
    if choices.ndim != 1 or choices.dtype.kind not in 'iu' or ((choices < 0) | (choices > 3)).any():
        raise ValueError('expected one two-bit template per original block')
    old, _ = pack_directory(base, ranges, profile, cap)
    _, cap, n, m, _ = HEADER.unpack_from(old)
    fields = HEADER.pack(BLIND if blind else FIXED, cap, n, m, _identity(profile, blind))
    return fields + old[HEADER.size:] + _pack(choices, 2)


def read_directory(data, profile, blind):
    if len(data) < HEADER.size:
        raise ValueError('incomplete render allocation header')
    magic, cap, n, m, digest = HEADER.unpack_from(data)
    if magic != (BLIND if blind else FIXED) or digest != _identity(profile, blind):
        raise ValueError('incorrect shared position policy')
    old = HEADER.pack(CENTER_MAGIC, cap, n, m, profile.fingerprint()) + data[HEADER.size:]
    return unpack_directory(old, profile)


def split_selectors(center_tail, blocks):
    n = (blocks+3)//4
    if len(center_tail) < n:
        raise ValueError('truncated render allocation templates')
    end = len(center_tail)-n
    return center_tail[:end], _unpack(center_tail[end:], blocks, 2)


def pilot_noise(wire):
    if len(wire) < len(SYNC):
        raise ValueError('missing noise pilot')
    return float(np.mean(np.abs(wire[:len(SYNC)]-SYNC)**2, dtype=np.float64))


class TemplateBank:
    """All ranks, quotas and rounding decisions can be reconstructed from received fields."""
    def __init__(self, counts, ranges, span):
        self.ranges = ranges
        self.blocks = len(counts)
        self.indices, self.bound = [], []
        ids, rank = [], []
        for level in (1, 2):
            radius, long_axis = ranges.fine.fields(counts, level)
            comp = np.nonzero(~long_axis)
            block_rows = np.repeat(np.arange(len(counts)), counts//(2 << level))
            ids.append(block_rows[comp[0]])
            rank.append((radius[comp]*np.asarray(span)[comp[1]])**2 * (2 << level))
            self.indices.append(comp)
            self.bound.append(radius[comp])
        self.block = np.concatenate(ids)
        self.sizes = np.bincount(self.block, minlength=len(counts))
        tie = (np.arange(len(self.block), dtype=np.int64)*2654435761) % (2**32)
        self.order = np.lexsort((tie, -np.concatenate(rank), self.block))
        self.starts = np.r_[0, self.sizes.cumsum()[:-1]].astype(int) if self.blocks else np.zeros(0,int)
        self.options = (self.sizes[:,None]*np.arange(4)+1)//3

    def rewards(self, bands, sensitivity, local, fixed, blind=None):
        result = []
        for k, level in enumerate((1, 2)):
            idx, radius = self.indices[k], self.bound[k]
            x = magnitude(bands[level][idx]/radius, local.alpha[level])
            if blind is None:
                gain = np.interp(x, MAGNITUDES, fixed[k])
            else:
                cls = blind.classes(level, radius)
                gain = np.empty(len(x))
                for j in (0, 1):
                    mask = cls == j
                    gain[mask] = np.interp(x[mask], MAGNITUDES, blind.rewards[k,j])
            result.append(sensitivity[k][idx] * radius**2 * gain)
        return np.concatenate(result)

    def select(self, rewards, available):
        """Choose a public density for each block by the gain of its actual candidate prefixes."""
        if not 0 <= available <= len(self.block) or rewards.shape != self.block.shape or not np.isfinite(rewards).all():
            raise ValueError('invalid render rewards or optional symbol budget')
        prefix = np.r_[0., np.cumsum(rewards[self.order], dtype=np.float64)]
        totals = prefix[self.starts[:, None]+self.options] - prefix[self.starts, None]
        scale = max(float(np.max(np.abs(rewards), initial=0.)), 1e-30)
        low, high = -2*scale, 2*scale
        best, distance = np.zeros(self.blocks, np.uint8), len(rewards)+1
        for _ in range(55):
            price = .5*(low+high)
            choices = np.argmax(totals-price*self.options, axis=1)
            used = int(self.options[np.arange(self.blocks),choices].sum())
            if abs(available-used) < distance:
                best, distance = choices.astype(np.uint8), abs(available-used)
            if used == available:
                break
            if used > available:
                low = price
            else:
                high = price
        return best

    def mask(self, choices, available):
        if (len(choices) != self.blocks or np.any(choices < 0) or np.any(choices > 3)
                or not 0 <= available <= len(self.block)):
            raise ValueError('invalid received layout or optional symbol budget')
        quotas = self.options[np.arange(self.blocks),choices].copy()
        delta = available-int(quotas.sum())
        if delta:
            room = self.sizes-quotas if delta > 0 else quotas
            numerator = room * abs(delta)
            whole = int(room.sum())
            correction = numerator//whole
            left = abs(delta)-int(correction.sum())
            correction[np.argsort(-(numerator % whole), kind='stable')[:left]] += 1
            quotas += correction if delta > 0 else -correction
        packed = np.empty(len(self.block), bool)
        packed[self.order] = np.arange(len(packed))-self.starts[self.block[self.order]] < quotas[self.block[self.order]]
        keep = [np.ones_like(d,bool) for d in self.ranges.fine.increments]
        offset = 0
        for j, idx in enumerate(self.indices, 1):
            end = offset+len(idx[0])
            keep[j][idx] = packed[offset:end]
            offset = end
        return keep


def budget(counts, ranges, cap, base_size, fine_size, total_directory_size, attributes):
    old_size = total_directory_size-(len(counts)+3)//4
    old_control = control_uses(old_size)
    fine, upper, xyz = center_schedule(ranges, counts, cap, base_size, fine_size, old_control, attributes)
    extra = control_uses(total_directory_size)-old_control
    ordinary = sum(np.count_nonzero(k & (long_axis == 0)) for k,long_axis in zip(fine[1:], ranges.fine.increments[1:]))
    if ordinary < extra:
        raise ValueError('insufficient optional geometry for this directory')
    return int(ordinary-extra), upper, int(xyz-extra)


def detail_gradients(point_gradient, counts):
    """Derivative of a render with respect to each signed group displacement in unit coordinates."""
    groups, _ = tree_sizes(counts)
    starts = np.cumsum(groups)-groups
    result = []
    for level in (1, 2):
        width = 2 << level
        first = np.sort(np.concatenate([starts[groups >= j+width]+j for j in range(0,8,width)]))
        rows = point_gradient[first[:,None]+np.arange(width)]
        result.append(.5*(rows[:,:width//2].sum(axis=1)-rows[:,width//2:].sum(axis=1)))
    return result
