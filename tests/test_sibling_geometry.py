import hashlib
import itertools
import struct
import zlib

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from gaussian_jscc.sibling_control import LayoutWaveform, PAYLOAD, _parities, _repair, control_uses
from gaussian_jscc.sibling_delivery import make_directory, pack_attributes, receive, unpack_attributes
from gaussian_jscc.sibling_geometry import (HEADER, _canonical, _expand, decode_layout, encode_layout,
                                           group_starts, join_centers, split_centers)
from gaussian_jscc.sibling_position_channel import PositionProfile, RATES, analyze, complex_noise, synthesize


@pytest.fixture(scope='module')
def control():
    with threadpool_limits(limits=2):
        yield LayoutWaveform()


def profile():
    return PositionProfile(np.full((len(RATES), 3), .08), np.full(len(RATES), 2.5))


def test_every_possible_eight_leaf_layout():
    labels = np.array(list(itertools.product(range(1, 4), repeat=8)))
    indices = np.broadcast_to(np.arange(8), labels.shape)
    ranks, order = _canonical(labels, indices)
    assert len(np.unique(ranks)) == 231
    np.testing.assert_array_equal(_expand(ranks, 8), np.take_along_axis(labels, order, axis=1))
    with pytest.raises(ValueError, match='group type'):
        _expand(np.array([231]), 8)


@pytest.mark.parametrize('siblings', [True, False])
def test_empty_deleted_blocks_and_every_binary_tail(siblings):
    for q in (np.array([], dtype=int), np.zeros(513, dtype=np.uint8),
              np.r_[np.zeros(256), 2, 3, np.zeros(254), 1].astype(int),
              np.random.default_rng(4).integers(0, 4, 537)):
        packet, ids = encode_layout(q, siblings=siblings)
        counts, got = decode_layout(packet)
        np.testing.assert_array_equal(got, q[ids])
        np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(q))
        np.testing.assert_array_equal(ids // 256, np.repeat(np.arange(len(counts)), counts))
    counts = np.arange(257)
    starts = group_starts(counts)
    covered = np.concatenate([(ids[:, None] + np.arange(w)).ravel() for w, ids in starts.items()])
    np.testing.assert_array_equal(np.sort(covered), np.arange(counts.sum()))


def test_checked_directory_rejects_corruption_with_valid_and_invalid_crc():
    body, _ = encode_layout(np.array([1, 2, 3, 1, 1, 1, 3, 2]))
    for damaged in (body[:-1], body+b'x', bytes([body[0] ^ 1])+body[1:]):
        with pytest.raises(ValueError):
            decode_layout(damaged)
    raw = bytearray(zlib.decompress(body[4:]))
    raw[-1] = 231  # one impossible eight-leaf rank, with an otherwise valid checksum
    with pytest.raises(ValueError, match='group type'):
        decode_layout(struct.pack('<I', zlib.crc32(raw)) + zlib.compress(raw))
    raw = HEADER.pack(b'SGT1', 1, 1) + b'\x01\x00'  # claims two live rows in a one-row block
    with pytest.raises(ValueError, match='occupancy'):
        decode_layout(struct.pack('<I', zlib.crc32(raw)) + zlib.compress(raw))


def test_parity_recovers_every_one_and_two_page_erasure():
    data = np.random.default_rng(6).integers(0, 256, (7, PAYLOAD), dtype=np.uint8)
    pages = [row.tobytes() for row in (*data, *_parities(data))]
    for number in (1, 2, 3):
        for missing in itertools.combinations(range(len(pages)), number):
            modified = [v if i not in missing else None for i, v in enumerate(pages)]
            if number < 3:
                assert _repair(modified) == data.tobytes()
            else:
                with pytest.raises(ValueError):
                    _repair(modified)


def test_control_recovers_or_refuses_without_oracle_or_free_boundaries(control):
    payload = np.random.default_rng(88).bytes(603)
    wave = control.transmit(payload)
    assert len(wave) == control_uses(len(payload))
    np.testing.assert_allclose((abs(wave[32:].reshape(-1, 192)) ** 2).mean(1), 1., atol=3e-6)
    data = wave + complex_noise(wave.shape, 41, 10.)
    assert control.receive(np.r_[data, np.ones(300, np.complex64)])[:2] == (payload, len(wave))
    with pytest.raises(ValueError):
        control.receive(wave[:-1])
    damaged = wave.copy()
    damaged[32+3*192:32+6*192] = 0
    with pytest.raises(ValueError):
        control.receive(damaged)
    reordered = wave.copy()
    pages = reordered[32+3*192:].reshape(-1, 192)
    pages[[0, 1]] = pages[[1, 0]]
    recovered, offset, erasures = control.receive(reordered)
    assert (recovered, offset, erasures) == (payload, len(wave), 2)
    with pytest.raises(ValueError, match='synchronization'):
        control.receive(-wave)


def test_geometry_pairs_share_noise_even_with_ties_and_tails():
    rng = np.random.default_rng(431)
    q = rng.integers(0, 4, 673)
    xyz = rng.integers(0, 65536, (len(q), 3)) / 65535.
    xyz[1::5] = xyz[::5][:len(xyz[1::5])]
    channel = profile()
    for finite in (True, False):
        results = []
        for siblings in (True, False):
            packet, ids = encode_layout(q, siblings=siblings)
            counts, _ = decode_layout(packet)
            band = analyze(xyz[ids], counts)
            np.testing.assert_allclose(synthesize(band, counts), xyz[ids], atol=1e-14)
            wave = channel.transmit(band, counts, snr=10, seed=11, noiseless=finite, paired_ids=ids)
            got = channel.receive(wave, counts)
            if finite:
                np.testing.assert_array_equal(np.rint(got*65535), np.rint(xyz[ids]*65535))
            results.append(got[np.argsort(ids)])
        np.testing.assert_allclose(*results, atol=1e-12)
    roots, details = split_centers(np.empty((0, 3)), np.array([0]))
    assert join_centers(roots, details, np.array([0])).shape == (0, 3)


def test_strict_full_receiver_withholds_moved_positions_despite_correct_tiers(control):
    q = np.array([1, 3, 0, 2, 3, 1, 0])
    layout, ids = encode_layout(q)
    counts, tiers = decode_layout(layout)
    channel = profile()
    rng = np.random.default_rng(44)
    xyz = rng.integers(0, 65536, (len(ids), 3)) / 65535.
    attr = rng.normal(size=(len(ids), 96)).astype(np.float32).view(np.complex64)
    codec_id = hashlib.sha256(b'frozen test endpoint').hexdigest()
    meta = make_directory(layout, [0, 0, 0, 1, 1, 1], np.ones((1, 3)), codec_id, channel, xyz)
    sig = channel.transmit(analyze(xyz, counts), counts, snr=10, seed=1, noiseless=True)
    head, body = control.transmit(meta), pack_attributes(attr, tiers)
    clean = np.r_[head, sig, body]
    result = receive(clean, control, channel, codec_id)
    assert result.exact_xyz16 and sum(result.uses) == len(clean)
    np.testing.assert_array_equal(result.unit, xyz)
    np.testing.assert_array_equal(result.tiers, q[ids])
    np.testing.assert_array_equal(pack_attributes(result.attributes, result.tiers), body)
    with pytest.raises(ValueError, match='burst length'):
        receive(clean[:-1], control, channel, codec_id)
    for corrupted in (sig.conj(), sig + complex_noise(sig.shape, 112, 10.)):
        attempted = np.r_[head, corrupted, body]
        assert len(attempted) == sum(result.uses)
        with pytest.raises(ValueError, match='withheld'):
            receive(attempted, control, channel, codec_id)
        tentative = receive(attempted, control, channel, codec_id, diagnostic=True)
        assert not tentative.exact_xyz16
        np.testing.assert_array_equal(tentative.tiers, tiers)
    with pytest.raises(ValueError):
        unpack_attributes(body[:-1], tiers)


@pytest.mark.parametrize('live', [False, True])
def test_empty_scene_or_single_q3_among_empty_blocks(control, live):
    q = np.zeros(769, dtype=np.uint8)
    if live:
        q[-1] = 3
    layout, ids = encode_layout(q)
    counts, tiers = decode_layout(layout)
    channel = profile()
    xyz = np.full((len(ids), 3), 571. / 65535)
    codec_id = '01' * 32
    directory = make_directory(layout, [0, 0, 0, 1, 2, 3], np.ones((len(counts), 3)), codec_id, channel, xyz)
    sig = channel.transmit(analyze(xyz, counts), counts, snr=10, noiseless=True, seed=3)
    body = pack_attributes(np.zeros((len(ids), 48), np.complex64), tiers)
    wire = np.r_[control.transmit(directory), sig, body]
    result = receive(wire, control, channel, codec_id)
    assert result.uses[2] == 48 * int(live)
    np.testing.assert_array_equal(result.unit, xyz)
    with pytest.raises(ValueError, match='shared model'):
        receive(wire, control, channel, '02' * 32)
