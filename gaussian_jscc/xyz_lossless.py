"""Lossless, order-preserving serialization of integer XYZ16 rows."""
import lzma
import struct
import zlib

import numpy as np


METHODS = {'delta_zigzag_zlib': 1, 'morton_xor_lzma': 2}
FRAME = struct.Struct('<4sBQI')


def morton_keys(xyz):
    keys = np.zeros(len(xyz), dtype=np.uint64)
    xyz = xyz.astype(np.uint64)
    for bit in range(16):
        for axis in range(3):
            keys |= ((xyz[:, axis] >> bit) & 1) << (3 * bit + axis)
    return keys


def morton_positions(keys):
    xyz = np.zeros((len(keys), 3), dtype=np.int32)
    for bit in range(16):
        for axis in range(3):
            xyz[:, axis] |= (((keys >> (3 * bit + axis)) & 1) << bit).astype(np.int32)
    return xyz


def byte_planes(words, width):
    return words.view(np.uint8).reshape(len(words), words.dtype.itemsize)[:, :width].T.copy().tobytes()


def unpack_planes(data, count, width, dtype):
    planes = np.frombuffer(data, dtype=np.uint8).reshape(width, count)
    words = np.zeros(count, dtype=dtype)
    words.view(np.uint8).reshape(count, words.dtype.itemsize)[:, :width] = planes.T
    return words


def encode(xyz, method):
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in 'iu':
        raise ValueError('expected a matrix of integer XYZ coordinates')
    if xyz.size and (xyz.min() < 0 or xyz.max() > 65535):
        raise ValueError('coordinates outside the 16-bit grid')
    xyz = xyz.astype(np.int32, copy=False)
    if method == 'delta_zigzag_zlib':
        delta = np.diff(xyz, axis=0, prepend=np.zeros((1, 3), dtype=np.int32))
        zigzag = ((delta << 1) ^ (delta >> 31)).astype('<u4')
        payload = zlib.compress(byte_planes(zigzag.T.copy().reshape(-1), 3), level=6)
    elif method == 'morton_xor_lzma':
        keys = morton_keys(xyz)
        # Each word preserves the changed bits relative to the preceding point.
        previous = np.zeros_like(keys)
        previous[1:] = keys[:-1]
        changes = np.bitwise_xor(keys, previous).astype('<u8')
        payload = lzma.compress(byte_planes(changes, 6), preset=3)
    else:
        raise ValueError('unknown XYZ coding method')
    return FRAME.pack(b'XZ16', METHODS[method], len(xyz), zlib.crc32(payload)) + payload


def decode(data, expected_count, *, expected_method=None):
    if len(data) < FRAME.size:
        raise ValueError('truncated XYZ frame')
    magic, mode, count, crc = FRAME.unpack_from(data)
    payload = data[FRAME.size:]
    if magic != b'XZ16' or count != expected_count or zlib.crc32(payload) != crc:
        raise ValueError('invalid XYZ frame header, count, or CRC')
    if expected_method is not None and mode != METHODS[expected_method]:
        raise ValueError('unexpected XYZ compression method')
    if mode == METHODS['delta_zigzag_zlib']:
        decoder = zlib.decompressobj()
        size = count * 9
        data = decoder.decompress(payload, size + 1)
        if len(data) != size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError('invalid XYZ delta payload length')
        values = unpack_planes(data, count * 3, 3, '<u4').astype(np.int32)
        delta = ((values >> 1) ^ -(values & 1)).reshape(3, count).T
        xyz = np.cumsum(delta, axis=0, dtype=np.int64)
        if xyz.size and (xyz.min() < 0 or xyz.max() > 65535):
            raise ValueError('XYZ delta positions outside the 16-bit grid')
        return xyz.astype(np.int32)
    if mode == METHODS['morton_xor_lzma']:
        decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 << 20)
        size = count * 6
        try:
            data = decoder.decompress(payload, max_length=size + 1)
        except lzma.LZMAError as error:
            raise ValueError('invalid XYZ Morton payload') from error
        if len(data) != size or not decoder.eof or decoder.unused_data:
            raise ValueError('invalid XYZ Morton payload length')
        return morton_positions(np.bitwise_xor.accumulate(unpack_planes(data, count, 6, '<u8')))
    raise ValueError('unknown XYZ frame mode')
