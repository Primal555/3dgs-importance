"""In-band, symbol-synchronous AWGN control for a batch of Gaussian blocks.

The sparse section dictionary and AMP follow the construction in Rush, Greig
and Venkataramanan (arXiv:1501.05892). This implementation uses its own page
size, per-page normalization, checksum and erasure protection.
"""
import hashlib
import struct
import zlib

import numpy as np
from scipy.special import softmax


# A section selects one public waveform (one byte). All 48 sections are superposed.
SECTIONS, USES, STRIPE = 48, 192, 32
PAYLOAD = SECTIONS - 4
BOOT = struct.Struct('<4sQ32s')
SYNC = np.random.default_rng(6791).choice(np.asarray([1, -1, 1j, -1j], np.complex64), 32)
PREFIX = len(SYNC) + 3 * USES


def _page(payload, sequence):
    crc = zlib.crc32(payload, zlib.crc32(struct.pack('<Q', sequence)))
    return payload + struct.pack('<I', crc)


def _field():
    exp = [1]
    for _ in range(254):
        v = exp[-1] << 1
        exp.append(v ^ 0x11d if v & 256 else v)
    ex = np.asarray(exp, np.uint8)
    log = np.zeros(256, np.int32)
    log[ex] = np.arange(255)
    mul = ex[(log[:, None] + log[None, :]) % 255]
    mul[0] = 0
    mul[:, 0] = 0
    return ex, mul, ex[(-log) % 255]


_WEIGHTS, _MUL, _INV = _field()


def _parities(data):
    weighted = _MUL[_WEIGHTS[:len(data), None], data]
    return np.stack((np.bitwise_xor.reduce(data, axis=0), np.bitwise_xor.reduce(weighted, axis=0)))


def _repair(pages):
    n = len(pages) - 2
    data = np.zeros((n, PAYLOAD), np.uint8)
    missing = []
    for i, part in enumerate(pages[:n]):
        if part is None:
            missing.append(i)
        else:
            data[i] = np.frombuffer(part, np.uint8)
    remaining = _parities(data)
    for i, part in enumerate(pages[n:]):
        if part is not None:
            remaining[i] ^= np.frombuffer(part, np.uint8)
    if len(missing) > sum(p is not None for p in pages[n:]):
        raise ValueError('unrecoverable layout page erasures')
    if len(missing) == 1:
        i = missing[0]
        data[i] = remaining[0] if pages[n] is not None else _MUL[_INV[_WEIGHTS[i]], remaining[1]]
    if len(missing) == 2:
        i, j = missing
        x = _MUL[_INV[_WEIGHTS[i] ^ _WEIGHTS[j]], remaining[1] ^ _MUL[_WEIGHTS[j], remaining[0]]]
        data[i], data[j] = x, remaining[0] ^ x
    if any(p is not None and p != row.tobytes() for p, row in zip(pages[n:], _parities(data))):
        raise ValueError('layout parity mismatch')
    return data.tobytes()


def control_uses(size):
    if size < 0:
        raise ValueError('negative control length')
    data = (size + PAYLOAD - 1) // PAYLOAD
    stripes = (data + STRIPE - 1) // STRIPE
    return PREFIX + (data + 2 * stripes) * USES


class PageWaveform:
    """Map 48 checksum-bearing bytes to a public superposition code of the selected width."""

    def __init__(self, width=USES):
        self.width = width
        n = 2 * width
        rng = np.random.default_rng(5317)
        self.dictionary = rng.normal(size=(n, 256 * SECTIONS)).astype(np.float32)
        self.dictionary /= np.linalg.norm(self.dictionary, axis=0)
        power = np.exp(-1.2 * np.linspace(0, 1, SECTIONS, dtype=np.float32))
        self.power = power * (n / power.sum())
        self.amplitude = np.sqrt(self.power)[:, None, None]

    def _encode_pages(self, rows):
        ids = np.frombuffer(b''.join(rows), np.uint8).reshape(-1, SECTIONS).astype(np.int64)
        wave = np.zeros((len(rows), 2 * self.width), np.float32)
        for section in range(SECTIONS):
            wave += self.dictionary[:, 256 * section + ids[:, section]].T * self.amplitude[section, 0, 0]
        # Each page, including the bootstrap and parity, has unit mean complex power.
        wave /= np.sqrt(2 * np.mean(wave ** 2, axis=1, keepdims=True))
        return wave.view(np.complex64)

    def _decode_pages(self, wire, sequences):
        # Approximate message passing, with accepted pages removed from subsequent iterations.
        y = (np.ascontiguousarray(wire).view(np.float32).T * np.float32(np.sqrt(2))).copy()
        residual = y.copy()
        estimate = np.zeros((SECTIONS, 256, len(wire)), np.float32)
        active = np.arange(len(wire))
        accepted = [None] * len(wire)
        for it in range(30):
            variance = np.maximum(np.mean(residual ** 2, axis=0), 0.04)
            obs = estimate + (self.dictionary.T @ residual).reshape(estimate.shape)
            posterior = softmax(obs * self.amplitude / variance, axis=1)
            if it >= 2:
                retry = []
                for j, hard in enumerate(posterior.argmax(1).T.astype(np.uint8)):
                    msg = hard.tobytes()
                    idx = active[j]
                    if msg == _page(msg[:PAYLOAD], int(sequences[idx])):
                        accepted[idx] = msg[:PAYLOAD]
                    else:
                        retry.append(j)
                if not retry:
                    break
                if len(retry) < len(active):
                    active = active[retry]
                    posterior, estimate = posterior[:, :, retry], estimate[:, :, retry]
                    y, residual, variance = y[:, retry], residual[:, retry], variance[retry]
            update = posterior * self.amplitude
            divergence = (self.power[:, None] * (1 - (posterior ** 2).sum(1))).sum(0) / (2 * self.width * variance)
            prediction = self.dictionary @ update.reshape(SECTIONS * 256, -1)
            residual = 0.1 * residual + 0.9 * (y - prediction + residual * divergence)
            estimate = 0.1 * estimate + 0.9 * update
        return accepted


class LayoutWaveform(PageWaveform):
    """Legacy 192-use pages, with two parity pages per 32 data pages."""

    def __init__(self):
        super().__init__(USES)

    def transmit(self, payload):
        header = _page(BOOT.pack(b'SGW1', len(payload), hashlib.sha256(payload).digest()), 0)
        head = self._encode_pages([header])[0]
        rows = []
        for offset in range(0, len(payload), STRIPE * PAYLOAD):
            stripe = payload[offset:offset + STRIPE * PAYLOAD]
            padded = stripe + bytes((-len(stripe)) % PAYLOAD)
            data = np.frombuffer(padded, np.uint8).reshape(-1, PAYLOAD)
            for row in (*data, *_parities(data)):
                rows.append(_page(row.tobytes(), len(rows) + 1))
        body = self._encode_pages(rows).ravel() if rows else np.empty(0, np.complex64)
        return np.concatenate((SYNC, head, head, head, body))

    def receive(self, wire):
        """The caller supplies a received burst. Return the verified control and first payload offset."""
        wire = np.asarray(wire)
        if wire.ndim != 1 or wire.dtype != np.complex64 or len(wire) < PREFIX:
            raise ValueError('incomplete layout bootstrap')
        if not np.isfinite(wire[:PREFIX]).all() or np.vdot(SYNC, wire[:len(SYNC)]).real < .65 * len(SYNC):
            raise ValueError('layout synchronization failed')
        header = wire[len(SYNC):PREFIX].reshape(3, USES).mean(axis=0, keepdims=True)
        block = self._decode_pages(header, [0])[0]
        if block is None:
            raise ValueError('layout bootstrap checksum failed')
        magic, size, expected = BOOT.unpack(block)
        end = control_uses(size)
        if magic != b'SGW1' or end > len(wire):
            raise ValueError('incorrect layout bootstrap length')
        pages = wire[PREFIX:end].reshape(-1, USES)
        if not np.isfinite(pages).all():
            raise ValueError('nonfinite layout waveform')
        received, result, erasures = [], bytearray(), 0
        for i in range(0, len(pages), 64):
            batch = pages[i:i + 64]
            decoded = self._decode_pages(batch, np.arange(i + 1, i + 1 + len(batch)))
            erasures += sum(page is None for page in decoded)
            received.extend(decoded)
            while len(received) >= STRIPE + 2:
                result.extend(_repair(received[:STRIPE + 2]))
                del received[:STRIPE + 2]
        if received:
            result.extend(_repair(received))
        payload = bytes(result[:size])
        if any(result[size:]) or hashlib.sha256(payload).digest() != expected:
            raise ValueError('whole layout digest mismatch')
        return payload, end, erasures
