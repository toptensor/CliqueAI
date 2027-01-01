"""Numpy version of GraphCodec, using the same format."""

import numpy as np
from CliqueAI.graph.codec import GraphCodec

_CODEC = GraphCodec()
_BASE = len(_CODEC.alphabet)
# 92**9 is the largest power that fits in an int64.
_GROUP_DIGITS = 9
_GROUP_BASE = _BASE**_GROUP_DIGITS
_ALPHABET = np.frombuffer(_CODEC.alphabet.encode("ascii"), dtype=np.uint8)
_INVALID_DIGIT = 255
_DIGIT_OF = np.full(256, _INVALID_DIGIT, dtype=np.uint8)
_DIGIT_OF[_ALPHABET] = np.arange(_BASE, dtype=np.uint8)


def _bits_to_digits(bits: np.ndarray, digit_count: int) -> np.ndarray:
    row_count, bit_count = bits.shape
    padding = -bit_count % 8
    group_count = -(-digit_count // _GROUP_DIGITS)
    groups = np.zeros((row_count, group_count), dtype=np.int64)
    for row, packed in enumerate(np.packbits(bits, axis=1)):
        value = int.from_bytes(packed.tobytes(), "big") >> padding
        for group in range(group_count - 1, -1, -1):
            value, groups[row, group] = divmod(value, _GROUP_BASE)

    digits = np.empty((row_count, group_count * _GROUP_DIGITS), dtype=np.uint8)
    for position in range(_GROUP_DIGITS - 1, -1, -1):
        groups, digits[:, position::_GROUP_DIGITS] = np.divmod(groups, _BASE)
    return digits[:, digits.shape[1] - digit_count :]


def _digits_to_bits(digits: np.ndarray, bit_count: int) -> np.ndarray:
    row_count, digit_count = digits.shape
    digits = np.pad(digits, ((0, 0), (-digit_count % _GROUP_DIGITS, 0)))
    groups = np.zeros((row_count, digits.shape[1] // _GROUP_DIGITS), dtype=np.int64)
    for position in range(_GROUP_DIGITS):
        groups = groups * _BASE + digits[:, position::_GROUP_DIGITS]

    byte_count = -(-bit_count // 8)
    padding = -bit_count % 8
    packed = bytearray()
    for row in groups.tolist():
        value = 0
        for group in row:
            value = value * _GROUP_BASE + group
        if value >> bit_count:
            raise ValueError("encoded matrix has a chunk that is out of range")
        packed += (value << padding).to_bytes(byte_count, "big")
    packed_rows = np.frombuffer(packed, dtype=np.uint8).reshape(row_count, byte_count)
    return np.unpackbits(packed_rows, axis=1, count=bit_count)


def encode_array(matrix: np.ndarray) -> str:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency matrix must be n×n")
    if matrix.diagonal().any():
        raise ValueError("diagonal must be all 0")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("adjacency matrix must be symmetric")

    n = matrix.shape[0]
    bits = np.concatenate(
        [np.zeros(0, dtype=np.uint8), *(matrix[i, i + 1 :] for i in range(n))]
    )
    full_bits = len(bits) - len(bits) % _CODEC.CHUNK_BITS
    parts = [
        _bits_to_digits(
            bits[:full_bits].reshape(-1, _CODEC.CHUNK_BITS), _CODEC.CHUNK_DIGITS
        )
    ]
    tail = bits[full_bits:]
    if len(tail):
        parts.append(
            _bits_to_digits(
                tail.reshape(1, -1), _CODEC._min_digits_for_bits(len(tail))
            )
        )
    header = _CODEC._enc_fixed_int(n, _CODEC.HDR_DIGITS)
    return header + "".join(_ALPHABET[part].tobytes().decode("ascii") for part in parts)


def decode_array(encoded: str) -> np.ndarray:
    if len(encoded) < _CODEC.HDR_DIGITS:
        raise ValueError("truncated header")
    n = _CODEC._dec_fixed_to_int(encoded[: _CODEC.HDR_DIGITS])
    # Check the length before allocating: n is untrusted.
    expected = _CODEC.encoded_length_for_n(n)
    if len(encoded) != expected:
        raise ValueError(
            f"length mismatch: got {len(encoded)}, expect {expected} for n={n}"
        )
    try:
        characters = np.frombuffer(encoded.encode("ascii"), dtype=np.uint8)
    except UnicodeEncodeError as error:
        raise ValueError("encoded matrix has an invalid base92 character") from error
    digits = _DIGIT_OF[characters[_CODEC.HDR_DIGITS :]]
    if (digits == _INVALID_DIGIT).any():
        raise ValueError("encoded matrix has an invalid base92 character")

    full_chunks, tail_bits = divmod(n * (n - 1) // 2, _CODEC.CHUNK_BITS)
    full_digits = full_chunks * _CODEC.CHUNK_DIGITS
    bits = _digits_to_bits(
        digits[:full_digits].reshape(-1, _CODEC.CHUNK_DIGITS), _CODEC.CHUNK_BITS
    ).reshape(-1)
    if tail_bits:
        tail = _digits_to_bits(digits[full_digits:].reshape(1, -1), tail_bits)
        bits = np.concatenate([bits, tail.reshape(-1)])

    matrix = np.zeros((n, n), dtype=np.uint8)
    start = 0
    for i in range(n - 1):
        end = start + n - 1 - i
        matrix[i, i + 1 :] = bits[start:end]
        start = end
    return matrix | matrix.T


def array_from_adjacency_list(adjacency_list: list[list[int]]) -> np.ndarray:
    n = len(adjacency_list)
    matrix = np.zeros((n, n), dtype=np.uint8)
    for node, neighbors in enumerate(adjacency_list):
        if not neighbors:
            continue
        if min(neighbors) < 0 or max(neighbors) >= n:
            raise ValueError("adjacency list contains an invalid neighbor")
        matrix[node, neighbors] = 1
    return matrix


def adjacency_list_from_array(matrix: np.ndarray) -> list[list[int]]:
    return [np.flatnonzero(row).tolist() for row in matrix]


def relabel(matrix: np.ndarray, new_labels: list[int]) -> np.ndarray:
    """Rename every vertex v to new_labels[v]."""
    old_labels = np.argsort(new_labels)
    return matrix[old_labels][:, old_labels]
