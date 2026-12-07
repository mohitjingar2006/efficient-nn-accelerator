"""Torch-free quantization arithmetic shared by calibration.py and quantization.py.

Everything here mirrors what the hardware does: UINT8 activations with a
zero-point, symmetric INT8 weights, and requantization with an unsigned 32-bit
multiplier followed by a right shift that rounds to nearest, ties to even.
"""
import math

import numpy as np

ACT_MAX = 255        # UINT8 activations: 0..255
WEIGHT_MAX = 127     # INT8 symmetric weights: -127..127
MINT_BITS = 32       # M_int is an unsigned 32-bit integer
MAX_SHIFT = 62       # n is a 6-bit field (0..63); 62 keeps 64-bit masks safe


# ---------------- Activations (asymmetric, UINT8) ----------------
def activation_qparams(x_min, x_max):
    """Scale (float) and zero-point (int) for an observed activation range."""
    # Real 0 must be exactly representable (zero padding, ReLU)
    x_min, x_max = min(float(x_min), 0.0), max(float(x_max), 0.0)
    if x_max == x_min:
        raise ValueError("activation range is empty (all values are zero)")
    scale = (x_max - x_min) / ACT_MAX
    zero_point = int(round(-x_min / scale))          # round-half-even
    return scale, min(max(zero_point, 0), ACT_MAX)


def quantize_activation(x, scale, zero_point):
    """Float array -> UINT8 values (held in int64): round(x / S) + Z."""
    q = np.round(np.asarray(x, dtype=np.float64) / scale) + zero_point
    return np.clip(q, 0, ACT_MAX).astype(np.int64)


# ---------------- Weights (symmetric, INT8) ----------------
def symmetric_weight_scales(weight, per_channel):
    """Sw = max|W| / 127, per output channel (axis 0) or per tensor.

    Always returns one scale per output channel (repeated if per tensor).
    """
    weight = np.asarray(weight, dtype=np.float64)
    flat = np.abs(weight).reshape(weight.shape[0], -1)
    max_abs = flat.max(axis=1) if per_channel else np.full(weight.shape[0], flat.max())
    if np.any(max_abs == 0):
        raise ValueError("a weight channel is all zeros; its scale is undefined")
    return max_abs / WEIGHT_MAX


# ---------------- Requantization: M = Sx*Sw/Sy ~ M_int / 2**n ----------------
def multiplier_to_fixed_point(m):
    """Return (M_int, n) with M_int in [2**31, 2**32) and M ~ M_int / 2**n."""
    if not m > 0:
        raise ValueError(f"multiplier must be positive, got {m}")
    mantissa, exponent = math.frexp(m)               # m = mantissa * 2**exponent
    m_int = round(mantissa * 2 ** MINT_BITS)         # round-half-even
    shift = MINT_BITS - exponent
    if m_int == 2 ** MINT_BITS:                      # rounded up to 2**32
        m_int >>= 1
        shift -= 1
    if not 1 <= shift <= MAX_SHIFT:
        raise ValueError(f"shift {shift} for multiplier {m} is outside 1..{MAX_SHIFT}")
    return int(m_int), int(shift)


def rounding_right_shift(x, n):
    """x / 2**n rounded to nearest, ties to even (int64 arrays, n >= 1).

    floor = x >> n and rem = the n bits shifted out, so x = floor + rem/2**n.
    """
    x = np.asarray(x, dtype=np.int64)
    n = np.asarray(n, dtype=np.int64)
    floor = np.right_shift(x, n)                     # arithmetic shift
    remainder = x - np.left_shift(floor, n)          # 0 <= remainder < 2**n
    half = np.left_shift(np.int64(1), n - 1)
    round_up = (remainder > half) | ((remainder == half) & ((floor & 1) == 1))
    return floor + round_up.astype(np.int64)


def requantize(acc, m_int, shift, zp_out, relu=True):
    """UINT8 output = round(ACC * M_int / 2**n) + Z_y, clamped.

    acc is a signed INT32 accumulator (held in int64); the product with the
    unsigned 32-bit M_int fits in 64 signed bits. With relu=True the lower
    clamp is Z_y, which is real 0, so the clamp is the ReLU.
    """
    product = np.asarray(acc, dtype=np.int64) * np.asarray(m_int, dtype=np.int64)
    q = rounding_right_shift(product, shift) + zp_out
    return np.clip(q, zp_out if relu else 0, ACT_MAX)