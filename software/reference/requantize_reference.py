"""Bit-accurate Python reference for the Requantize unit (rtl/requantize.sv).

    product  = ACC * M_int
    rounded  = RNE(product / 2**shift)
    quantized = rounded + zero_point
    result   = clamp(quantized, zero_point, 255)

The output is an 8-bit registered value. This models the arithmetic and
register update rule, not individual gates or clock edges.
"""

from operator import index
import sys
from pathlib import Path
from mac_reference import _check, _check_acc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"quantization"))
from quant_utils import requantize


MULTIPLIER_MIN, MULTIPLIER_MAX = 0, 2**32 - 1
SHIFT_MIN, SHIFT_MAX = 1, 62
ZERO_POINT_MIN, ZERO_POINT_MAX = 0, 255


# ---------------- Operand checks ----------------

def _check_multiplier(multiplier):
    """Validate an unsigned UINT32 multiplier."""
    return _check(
        multiplier,
        MULTIPLIER_MIN,
        MULTIPLIER_MAX,
        "multiplier"
    )


def _check_shift(shift):
    """Validate the supported right-shift range."""
    shift = index(shift)

    if not SHIFT_MIN <= shift <= SHIFT_MAX:
        raise ValueError(
            f"shift {shift} is outside [{SHIFT_MIN}, {SHIFT_MAX}]"
        )

    return shift


def _check_zero_point(zero_point):
    """Validate an unsigned UINT8 zero point."""
    return _check(
        zero_point,
        ZERO_POINT_MIN,
        ZERO_POINT_MAX,
        "zero point"
    )


# ---------------- Arithmetic ----------------

def requantize_value(accumulator, multiplier, shift, zero_point):
    """Calculate one requantized UINT8 output."""

    accumulator = _check_acc(accumulator)
    multiplier = _check_multiplier(multiplier)
    shift = _check_shift(shift)
    zero_point = _check_zero_point(zero_point)

    return int(
        requantize(
            accumulator,
            multiplier,
            shift,
            zero_point,
            relu=True
        )
    )


# ---------------- Registered Requantize unit ----------------

class RequantizeUnit:
    """One Requantize unit: an 8-bit output register plus its update rule."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Synchronous active-low reset."""
        self.result = 0

    def cycle(
        self,
        rst_n=True,
        requantize_enable=False,
        accumulator=0,
        multiplier=0,
        shift=1,
        zero_point=0
    ):
        """Model one clock edge of the output register.

        Priority:
        1. Synchronous active-low reset
        2. requantize_enable
        3. Hold previous result
        """

        if not rst_n:
            self.reset()

        elif requantize_enable:
            self.result = requantize_value(
                accumulator,
                multiplier,
                shift,
                zero_point
            )

        return self.result