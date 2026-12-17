"""VAX F_floating (``VAX_REAL``) decoding.

Layout of the four bytes as stored in the file::

    byte0 byte1 | byte2 byte3
    \\_ word1 _/   \\_ word2 _/      (each word little-endian)

    word1 = s eeeeeeee mmmmmmm      sign, 8-bit excess-128 exponent, mantissa hi
    word2 = mmmmmmmmmmmmmmmm        mantissa lo

    value = (-1)^s * 0.1m (binary) * 2^(e - 128)

Putting ``word1`` in the high half and ``word2`` in the low half gives a bit
pattern with the same field layout as IEEE-754 single precision, whose value is
``1.m * 2^(e - 127)``.  Because ``0.1m = 1.m / 2`` the two differ by exactly a
factor of four::

    vax_value = ieee_value / 4

Dividing by 2 instead of 4 (an off-by-one in the exponent) doubles every number
in the cube: latitudes come out as +-150 degrees and I/F is twice too bright.

ISIS-2 special values (NULL, saturation flags, "filled") all have
``word1 == 0xFFFF``, i.e. exponent 255, which is NaN in the IEEE view.  They are
returned as NaN, and :func:`special_code` reports which flag each one was.
"""

from __future__ import annotations

import numpy as np

# word2 of the ISIS-2 special values (word1 is always 0xFFFF).
SPECIAL_WORD2 = {
    0xFFFF: "NULL",
    0xFFFE: "LOW_REPR_SATURATION",
    0xFFFD: "LOW_INSTR_SATURATION",
    0xFFFC: "HIGH_INSTR_SATURATION",
    0xFFFB: "HIGH_REPR_SATURATION",
    0xFFF9: "FILLED",
}


def _words(buf: bytes | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = np.frombuffer(buf, dtype="<u2")
    if raw.size % 2:
        raise ValueError("VAX_REAL buffer length must be a multiple of 4 bytes")
    raw = raw.reshape(-1, 2)
    return raw[:, 0], raw[:, 1]


def vax_f_to_float(buf: bytes | np.ndarray) -> np.ndarray:
    """Decode a buffer of VAX F_floating numbers to float64 (NaN for specials)."""
    w1, w2 = _words(buf)
    bits = (w1.astype(np.uint32) << 16) | w2.astype(np.uint32)
    exponent = (w1 >> 7) & 0xFF
    with np.errstate(invalid="ignore"):
        val = bits.view(np.float32).astype(np.float64) / 4.0
    # VAX exponent 0 is true zero (sign 0) or a reserved operand (sign 1).
    val[exponent == 0] = 0.0
    # Exponent 255 is where every ISIS special value lives.
    val[exponent == 0xFF] = np.nan
    return val


def special_code(buf: bytes | np.ndarray) -> np.ndarray:
    """Return word2 where the value is an ISIS special value, else 0."""
    w1, w2 = _words(buf)
    return np.where(w1 == 0xFFFF, w2, 0).astype(np.uint16)


def float_to_vax_f(values: np.ndarray) -> bytes:
    """Encode floats as VAX F_floating (used by the tests to build cubes)."""
    v = np.asarray(values, dtype=np.float64)
    out = np.zeros((v.size, 2), dtype="<u2")
    flat = v.ravel()
    nan = ~np.isfinite(flat)
    ieee = (np.where(nan, 0.0, flat) * 4.0).astype(np.float32)
    bits = ieee.view(np.uint32)
    out[:, 0] = (bits >> 16).astype(np.uint16)
    out[:, 1] = (bits & 0xFFFF).astype(np.uint16)
    zero = (flat == 0.0) & ~nan
    out[zero] = 0
    out[nan] = 0xFFFF  # NULL
    return out.tobytes()
