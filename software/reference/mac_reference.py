"""Bit-accurate Python reference for one MAC unit (the model for rtl/mac.sv).

    P_k       = Qx_k * Qw_k            UINT8 x INT8 -> signed INT16
    ACC_{k+1} = ACC_k + sext32(P_k)    signed INT32

This models the arithmetic and the accumulator register update rule, not
individual gates or clock edges. The accumulator is never allowed to overflow
silently: a result outside signed INT32 raises AccumulatorOverflowError.
"""
from collections import namedtuple
from operator import index

ACT_MIN, ACT_MAX = 0, 255                    # UINT8 activation
WEIGHT_MIN, WEIGHT_MAX = -128, 127           # INT8 weight
PRODUCT_BITS, ACC_BITS = 16, 32
ACC_MIN, ACC_MAX = -(2 ** 31), 2 ** 31 - 1   # signed INT32

K_CONV1 = 3 * 3 * 3      # 27 MACs per output
K_CONV2 = 16 * 3 * 3     # 144 MACs per output

# One accumulation step, kept when a MacUnit is created with record=True
MacStep = namedtuple("MacStep", "k qx qw product acc")


class AccumulatorOverflowError(ArithmeticError):
    """The accumulator result does not fit in signed INT32."""


# ---------------- Two's-complement helpers ----------------
def _check_width(bits, name="width"):
    bits = index(bits)                       # must be a whole number
    if bits <= 0:
        raise ValueError(f"{name} must be a positive integer, got {bits}")
    return bits


def signed_to_bits(value, bits):
    """Signed integer -> unsigned two's-complement bit pattern of the given width."""
    bits = _check_width(bits)
    if not -(1 << (bits - 1)) <= value < (1 << (bits - 1)):
        raise ValueError(f"{value} does not fit in signed {bits} bits")
    return value & ((1 << bits) - 1)


def bits_to_signed(pattern, bits):
    """Bit pattern -> signed integer."""
    bits = _check_width(bits)
    sign = 1 << (bits - 1)
    return (pattern & (sign - 1)) - (pattern & sign)


def sign_extend(pattern, from_bits, to_bits):
    """Widen a bit pattern by copying its top bit, like {{16{p[15]}}, p} in RTL."""
    from_bits = _check_width(from_bits, "source width")
    to_bits = _check_width(to_bits, "target width")
    if to_bits < from_bits:
        raise ValueError("Target width must be >= source width")
    if pattern < 0 or pattern >> from_bits:
        raise ValueError(f"pattern {pattern:#x} is not an unsigned {from_bits}-bit value")
    if pattern & (1 << (from_bits - 1)):
        pattern |= ((1 << (to_bits - from_bits)) - 1) << from_bits
    return pattern


# ---------------- Operand checks ----------------
def _check(value, low, high, name):
    value = index(value)                     # rejects floats, accepts numpy ints
    if not low <= value <= high:
        raise ValueError(f"{name} {value} is outside [{low}, {high}]")
    return value


def _check_activation(qx):
    return _check(qx, ACT_MIN, ACT_MAX, "activation")


def _check_weight(qw):
    return _check(qw, WEIGHT_MIN, WEIGHT_MAX, "weight")


def _check_acc(acc, name="accumulator"):
    return _check(acc, ACC_MIN, ACC_MAX, name)


# ---------------- Arithmetic ----------------
def multiply(qx, qw):
    """UINT8 x INT8 -> signed INT16 product (range -32640 .. 32385)."""
    product = _check_activation(qx) * _check_weight(qw)
    signed_to_bits(product, PRODUCT_BITS)    # raises if it would not fit INT16
    return product


def extend_product(product):
    """Sign-extend the INT16 product to 32 bits, as the RTL does before adding."""
    pattern = sign_extend(signed_to_bits(product, PRODUCT_BITS),
                          PRODUCT_BITS, ACC_BITS)
    return bits_to_signed(pattern, ACC_BITS)


def mac(acc, qx, qw):
    """One accumulation: returns acc + sext32(qx * qw), or raises on overflow."""
    acc = _check_acc(acc)
    product = multiply(qx, qw)
    result = acc + extend_product(product)
    if not ACC_MIN <= result <= ACC_MAX:
        raise AccumulatorOverflowError(
            f"{acc} + {product} = {result} does not fit in signed INT32")
    return result


class MacUnit:
    """One MAC unit: a 32-bit accumulator register plus its update rule."""

    def __init__(self, record=False):
        self.record = record
        self.reset()

    def reset(self):
        "rst_n: active-low synchronous reset"
        self.acc = 0;
        self.trace = []
        self._k = 0

    def init(self, corrected_bias=0):
        """mac_init: load the initial value (the corrected bias)."""
        self.acc = _check_acc(corrected_bias, "initial value")
        self.trace = []
        self._k = 0

    def clear(self):
        "mac_clear: clears the accumulator i.e. sets the accumulator to zero."
        self.acc = 0

    def accumulate(self, qx, qw):
        """mac_enable: add one product. The state is unchanged if this raises."""
        self.acc = mac(self.acc, qx, qw)
        if self.record:
            qx, qw = index(qx), index(qw)
            self.trace.append(MacStep(self._k, qx, qw, qx * qw, self.acc))
        self._k += 1
        return self.acc

    def cycle(self, rst_n=True, mac_init=False, mac_clear=False, mac_enable=False, qx=0, qw=0, corrected_bias=0):

        """One clock edge of the accumulator register.

        Priority:
        1. Synchronous active-low reset
        2. mac_init
        3. mac_clear
        4. mac_enable
        5. Hold previous value
        """
        if(not rst_n):
            self.reset()
        elif mac_init:
            self.init(corrected_bias)
        elif mac_clear:
            self.clear()
        elif mac_enable:
            self.accumulate(qx, qw)
        return self.acc

    def run(self, activations, weights, corrected_bias=0):
        """Initialise to mac_init, accumulate every (activation, weight) pair, return ACC."""
        if len(activations) != len(weights):
            raise ValueError(f"{len(activations)} activations but {len(weights)} weights")
        self.init(corrected_bias)
        for qx, qw in zip(activations, weights):
            self.accumulate(qx, qw)
        return self.acc


def mac_reference(activations, weights, init=0):
    """ACC = mac_init + sum(Qx_k * Qw_k), with the hardware's widths and overflow check."""
    return MacUnit().run(activations, weights, init)