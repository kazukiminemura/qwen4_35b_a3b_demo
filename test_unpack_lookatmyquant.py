import unittest

import numpy as np

from unpack_lookatmyquant import decode_rotated


class PackedWeightsTest(unittest.TestCase):
    def test_six_bit_symbols_cross_word_boundaries_before_inverse_rotation(self):
        symbols = np.array([1, 7, 39, 63, 4, 61, 32, 52], dtype=np.float32)
        offsets = np.arange(8, dtype=np.int64) * 6
        packed = sum(int(value) << int(offset) for value, offset in zip(symbols, offsets))
        words = np.array([[packed & 0xFFFFFFFF, packed >> 32]], dtype=np.uint32)
        signs = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int8)
        norm = np.float32(1 / np.sqrt(8))
        transform = np.array([
            [(-1) ** ((row & column).bit_count() % 2) for column in range(8)]
            for row in range(8)
        ], dtype=np.float32)
        actual = decode_rotated(
            words, np.array([0.25], dtype=np.float32), np.arange(64, dtype=np.float32),
            signs, offsets, np.uint64(63), norm,
        )
        expected = (symbols[None, :] * 0.25) @ transform * norm * signs
        np.testing.assert_array_equal(actual, expected)
