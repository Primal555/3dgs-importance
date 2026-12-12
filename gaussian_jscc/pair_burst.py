"""Transmit and receive one ordered burst; only the evaluator knows source point identities."""
from dataclasses import dataclass

import numpy as np

from . import pair_analog as analog, pair_frame as frame
from .sibling_control import SYNC
from .sibling_delivery import Received
from .sibling_render_allocation import pilot_noise


def repeat_level(width):
    return {16: 10, 8: 4, 4: None}[width]


def maxima(counts, q):
    return np.maximum.reduceat(q, np.cumsum(counts)-counts) if len(counts) else np.empty(0, np.uint8)


def gain_observations(codec, gains, seed, snr):
    result = np.empty((*gains.shape, 2), np.complex64)
    for k in range(3):
        clean = codec.symbols(np.log2(gains[:, k].astype(float)), k)
        for copy in range(2):
            result[:, k, copy] = analog.observed(clean, seed+1009*k+15227*copy, snr)
    return result


def transmit(counts, schedules, tiers, received_attributes, gains, world_wave, xyz_wave, xyz_ledger, width, copies,
             *, neural_ranges=False, range_slot=1):
    """All arrays of samples here already have their paired, per-physical-section AWGN if appropriate."""
    if copies not in (1, 2) or np.any((counts < 1) | (counts > frame.BLOCK)):
        raise ValueError('invalid gain schedule or occupancy')
    if not len(counts):
        if len(tiers) or len(schedules) or len(received_attributes) or len(gains):
            raise ValueError('empty scene has payload')
        head = frame.framing(counts, [], [], width, copies, neural_ranges=neural_ranges, range_slot=range_slot)
        return head, dict(framing=len(head), world=0, range=0, position=0, center_repeat=0, gain=0, attributes=0)
    levels = maxima(counts, tiers)
    spans, sections = [], []
    offsets = np.r_[0, np.cumsum(counts)]
    gain_uses, attr_uses = len(counts)*copies, len(tiers)*8
    for ib in range(0, len(counts), frame.TILE):
        stop = min(ib+frame.TILE, len(counts))
        rows = slice(offsets[ib], offsets[stop])
        q = tiers[rows]
        size = 0
        for k, (lo, hi) in enumerate(((8, 24), (24, 48)), 1):
            side = gains[ib:stop, k, :copies][levels[ib:stop] > k].ravel()
            data = received_attributes[rows, lo:hi][q > k].ravel()
            sections.extend((side, data))
            size += side.size + data.size
            gain_uses += side.size
            attr_uses += data.size
        spans.append(size)
    head = frame.framing(counts, spans, schedules, width, copies, neural_ranges=neural_ranges, range_slot=range_slot)
    ledger = dict(framing=len(head), world=len(world_wave), **xyz_ledger, gain=gain_uses, attributes=attr_uses)
    wire = np.concatenate([head, world_wave, xyz_wave, gains[:, 0, :copies].ravel(),
                           received_attributes[:, :8].ravel(), *sections])
    if sum(ledger.values()) != len(wire):
        raise ArithmeticError('physical sections differ from charged uses')
    return wire, ledger


@dataclass
class Reception:
    scene: Received
    valid: list
    samples: np.ndarray
    power: float
    copies: int


def gain_noise_from_repeats(reception):
    """Pool known pilot residuals and independent equal-waveform differences; use no transmitted gain."""
    if reception.copies != 2:
        raise ValueError('gain cross-check requires two received observations')
    levels = maxima(reception.scene.counts, reception.scene.tiers)
    active = levels[:, None] > np.arange(3)
    samples = reception.samples[active]
    energy = np.sum(abs(samples[:,0]-samples[:,1])**2, dtype=np.float64)*.5
    return (len(SYNC)*reception.power + energy)/(len(SYNC)+len(samples))


def estimate_gains(codec, samples, levels, power, *, separate=False):
    gain = np.ones((len(levels), 3), np.float32)
    for k in range(3):
        active = levels > k
        obs = samples[active, k]
        if separate:
            if obs.shape[1] != 2:
                raise ValueError('separate gain estimates require two observations')
            logs = .5*(codec.estimate(obs[:, :1], k, power) + codec.estimate(obs[:, 1:], k, power))
        else:
            logs = codec.estimate(obs, k, power)
        gain[active, k] = np.exp2(logs)
    return gain


def receive(wire, position_profile, gain_codec, *, range_decoder=None, separate_gains=False, range_slot=1):
    """The only receiver inputs are the burst and two preinstalled, scene-independent models."""
    counts, q, spans, valid, width, copies, offset = frame.parse_frame(
        wire, neural_ranges=range_decoder is not None, range_slot=range_slot)
    power = pilot_noise(wire)
    if not len(counts) and offset == len(wire):
        empty = np.empty((0,3),np.float32)
        scene = Received(counts, q, np.array([0,0,0,1,1,1],np.float32), empty, empty,
                         np.empty((0,48),np.complex64), True, 0, (offset,0,0))
        return Reception(scene,valid,np.empty((0,3,copies),np.complex64),power,copies)
    head = offset
    end = offset + analog.WORLD_COPIES*6*len(analog.WORLD_FREQ)
    bounds = analog.read_world(wire[offset:end])
    unit, offset = analog.read_geometry(wire, end, position_profile, counts, repeat_level(width),
                                        range_decoder=range_decoder, pilot=power)
    if not np.isfinite(unit).all():
        raise ValueError('nonfinite received coordinates')
    xyz_uses = offset-head
    samples = np.zeros((len(counts), 3, copies), np.complex64)
    end = offset + len(counts)*copies
    samples[:, 0] = wire[offset:end].reshape(len(counts), copies)
    offset, end = end, end + len(q)*8
    attributes = np.zeros((len(q), 48), np.complex64)
    attributes[:, :8] = wire[offset:end].reshape(len(q), 8)
    offset = end
    if len(wire)-offset != sum(int(v) for v in spans):
        raise ValueError('enhancement lengths do not match the delivered burst')
    starts = np.r_[0, np.cumsum(counts)]
    levels = maxima(counts, q)
    for i, span in enumerate(spans):
        ib, stop = i*frame.TILE, min((i+1)*frame.TILE, len(counts))
        rows = slice(starts[ib], starts[stop])
        tile = q[rows]
        expected = (np.count_nonzero(tile >= 2)*16 + np.count_nonzero(tile == 3)*24
                    + copies*(np.count_nonzero(levels[ib:stop] >= 2)+np.count_nonzero(levels[ib:stop] == 3)))
        if not valid[i] or int(span) != expected:
            q[rows] = 1
            levels[ib:stop] = 1
            valid[i] = False
            offset += int(span)
            continue
        for k, (lo, hi) in enumerate(((8, 24), (24, 48)), 1):
            blocks, points = levels[ib:stop] > k, tile > k
            end = offset + np.count_nonzero(blocks)*copies
            samples[ib:stop, k][blocks] = wire[offset:end].reshape(-1, copies)
            offset, end = end, end + np.count_nonzero(points)*(hi-lo)
            attributes[rows, lo:hi][points] = wire[offset:end].reshape(-1, hi-lo)
            offset = end
    gain = estimate_gains(gain_codec, samples, levels, power, separate=separate_gains)
    scene = Received(counts, q, bounds, gain, unit, attributes, False, valid.count(False),
                     (head, xyz_uses, len(wire)-head-xyz_uses))
    return Reception(scene, valid, samples, power, copies)
