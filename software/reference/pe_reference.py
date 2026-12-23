"""Python reference for one processing element (the model for rtl/processing_element.sv).

    ACC = corrected_bias + sum(Qx_k * Qw_k)     MacUnit, signed INT32
    R   = RNE(ACC * M_int / 2**n)               signed INT32 x unsigned UINT32 -> INT64
    Y   = R + Zy
    Qy  = clip(Y, lower, 255)                   lower = Zy with ReLU, else 0

RNE is round to nearest, ties to even. With ReLU the lower clamp is Zy because
Zy is the integer that represents real 0, so this is max(0, real value).

Python reference models for one processing element
(the hardware model for rtl/processing_element.sv).

This module provides two reference models:

1. Arithmetic-level model:
   Verifies the mathematical PE computation, including MAC operations,
   corrected bias, fixed-point requantization, rounding, and saturation.

2. Cycle-accurate model:
   Verifies sequential register updates and control behaviour,
   including reset, initialization, accumulation, clearing,
   requantization, and hold operations.

The arithmetic model reuses MacUnit from mac_reference.py and
rounding_right_shift from quant_utils.py.
The cycle-accurate model reuses MacUnit and RequantizeUnit to
model the PE's internal registers and clock-cycle behaviour.

"""
import sys
from collections import namedtuple
from operator import index
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))                          # mac_reference
sys.path.insert(0, str(_HERE.parent / "quantization"))  # quant_utils
import numpy as np  # noqa: E402
import quant_utils as qu  # noqa: E402
from mac_reference import (ACC_MAX, ACC_MIN, WEIGHT_MAX, WEIGHT_MIN,  # noqa: E402
                           MacUnit)
from requantize_reference import RequantizeUnit

# Arithmetic level reference

M_INT_MAX = 2 ** 32 - 1          # M_int is an unsigned 32-bit integer
SHIFT_MIN, SHIFT_MAX = 1, qu.MAX_SHIFT
OUT_MAX = qu.ACT_MAX             # UINT8 output: 0..255

# Every stage of one PE computation, for debugging and golden vectors:
#   acc     INT32 accumulator after the last MAC
#   rounded RNE(acc * M_int / 2**n)
#   biased  rounded + Zy, before clamping
#   output  UINT8 result after ReLU and saturation
PEResult = namedtuple("PEResult", "acc rounded biased output")


def _check_int(value, low, high, name):
    value = index(value)                       # rejects floats, accepts numpy ints
    if not low <= value <= high:
        raise ValueError(f"{name} {value} is outside [{low}, {high}]")
    return value


def compute_corrected_bias(qb, weights, input_zero_point):
    """C = Qb - Zx * sum(Qw): the initial accumulator value, precomputed in software."""
    qb = _check_int(qb, ACC_MIN, ACC_MAX, "bias")
    zx = _check_int(input_zero_point, 0, OUT_MAX, "input zero-point")
    weight_values = [_check_int(w, WEIGHT_MIN, WEIGHT_MAX, "weight") for w in weights]
    corrected = qb - zx * sum(weight_values)
    return _check_int(corrected, ACC_MIN, ACC_MAX, "corrected bias")


def requantize_accumulator(acc, multiplier, shift, output_zero_point, relu=True):
    """Requantizer, zero-point add and clamp. Returns (rounded, biased, output)."""
    acc = _check_int(acc, ACC_MIN, ACC_MAX, "accumulator")
    m_int = _check_int(multiplier, 0, M_INT_MAX, "multiplier M_int")
    shift = _check_int(shift, SHIFT_MIN, SHIFT_MAX, "shift")
    zy = _check_int(output_zero_point, 0, OUT_MAX, "output zero-point")

    # M_int is unsigned: it is used as-is, never sign-extended
    product = acc * m_int
    if not -(2 ** 63) <= product < 2 ** 63:
        raise OverflowError(f"{acc} * {m_int} does not fit in signed INT64")

    rounded = int(qu.rounding_right_shift(np.int64(product), shift))
    biased = rounded + zy                      # zero point is added after rounding
    lower = zy if relu else 0
    output = min(max(biased, lower), OUT_MAX)
    return rounded, biased, output


def pe_compute(activations, weights, corrected_bias, multiplier, shift,
               output_zero_point, relu=True):
    """Run one PE for one output element and return every stage as a PEResult."""
    acc = MacUnit().run(activations, weights, corrected_bias)
    rounded, biased, output = requantize_accumulator(
        acc, multiplier, shift, output_zero_point, relu)
    return PEResult(acc, rounded, biased, output)


def pe_reference(activations, weights, corrected_bias, multiplier, shift,
                 output_zero_point, relu=True):
    """UINT8 output of one PE: MAC, requantize, add Zy, ReLU, saturate.

    activations: UINT8 values, weights: INT8 values (same length K),
    corrected_bias: INT32 initial accumulator, multiplier: M_int (UINT32),
    shift: n (1..62), output_zero_point: Zy (0..255).
    """
    return pe_compute(activations, weights, corrected_bias, multiplier, shift,
                      output_zero_point, relu).output

# Cycle-accurate reference

class ProcessingElementUnit:

    """Cycle-accurate reference model for one processing element."""   

    def __init__(self):
        self.mac = MacUnit()
        self.requantizer = RequantizeUnit()
    
    @property
    def accumulator(self):
        return self.mac.acc
    
    @property
    def result(self):
        return self.requantizer.result

    def cycle(
        self,
        rst_n=True,
        mac_init=False,
        mac_clear=False,
        mac_enable=False,
        corrected_bias=0,
        activation=0,
        weight=0,
        requantize_enable=False,
        multiplier=0,
        shift=1,
        zero_point=0
    ):
        """Model one rising clock edge of the processing element.

        The requantizer uses the accumulator value from before the clock edge,
        matching the nonblocking assignment behaviour of the RTL.
        """
        old_acc = self.accumulator
        # Requantization uses the accumulator value from before the current clock edge.
        self.requantizer.cycle(
            rst_n=rst_n,
            requantize_enable=requantize_enable,
            accumulator=old_acc,
            multiplier=multiplier,
            shift=shift,
            zero_point=zero_point
        )

        self.mac.cycle(
            rst_n=rst_n,
            mac_init=mac_init,
            mac_clear=mac_clear,
            mac_enable=mac_enable,
            corrected_bias=corrected_bias,
            qx=activation,
            qw=weight
        )

        return self.result
