"""Tests for software/reference/mac_reference.py.

    python3 verification/tests/test_mac_reference.py -v
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "software" / "reference"))
import mac_reference as mr  # noqa: E402

CONV_SIZES = {"conv1": mr.K_CONV1, "conv2": mr.K_CONV2}


class TestArithmetic(unittest.TestCase):
    def test_spec_example(self):
        """Initial 10, activations [2,3,4], weights [5,6,7] -> 20, 38, 66."""
        unit = mr.MacUnit(record=True)
        self.assertEqual(unit.run([2, 3, 4], [5, 6, 7], corrected_bias=10), 66)
        self.assertEqual([step.acc for step in unit.trace], [20, 38, 66])
        self.assertEqual([step.product for step in unit.trace], [10, 18, 28])

    def test_max_positive_product(self):
        """255 x 127 = 32385: the largest INT16 product, 0x7E81 (sign bit clear)."""
        product = mr.multiply(255, 127)
        self.assertEqual(product, 32385)
        self.assertEqual(mr.signed_to_bits(product, 16), 0x7E81)
        self.assertEqual(mr.sign_extend(0x7E81, 16, 32), 0x00007E81)
        self.assertEqual(mr.mac(0, 255, 127), 32385)

    def test_max_negative_product(self):
        """255 x -128 = -32640: the most negative product, 0x8080 (sign bit set)."""
        product = mr.multiply(255, -128)
        self.assertEqual(product, -32640)
        self.assertEqual(mr.signed_to_bits(product, 16), 0x8080)
        self.assertEqual(mr.sign_extend(0x8080, 16, 32), 0xFFFF8080)
        self.assertEqual(mr.mac(0, 255, -128), -32640)

    def test_extremes_over_every_input_pair(self):
        """All 256 x 256 operand pairs: the extremes above are the true extremes."""
        products = [mr.multiply(x, w) for x in range(256) for w in range(-128, 128)]
        self.assertEqual(len(products), 65536)
        self.assertEqual(max(products), 32385)
        self.assertEqual(min(products), -32640)

    def test_product_is_sign_extended_not_zero_extended(self):
        product = mr.multiply(255, -128)                       # -32640
        pattern16 = mr.signed_to_bits(product, 16)
        self.assertEqual(pattern16, 0x8080)
        self.assertEqual(mr.sign_extend(pattern16, 16, 32), 0xFFFF8080)
        self.assertEqual(mr.extend_product(product), -32640)
        self.assertEqual(mr.mac(100, 255, -128), 100 - 32640)  # zero-extension would give +32896

    def test_operand_ranges(self):
        for bad_x in (-1, 256):
            with self.assertRaises(ValueError):
                mr.multiply(bad_x, 1)
        for bad_w in (-129, 128):
            with self.assertRaises(ValueError):
                mr.multiply(1, bad_w)
        with self.assertRaises(TypeError):
            mr.multiply(1.0, 1)

    def test_sign_extend_validates_widths(self):
        self.assertEqual(mr.sign_extend(0b101, 3, 3), 0b101)          # same width is allowed
        self.assertEqual(mr.sign_extend(0b101, 3, 8), 0b11111101)
        self.assertEqual(mr.sign_extend(0b011, 3, 8), 0b00000011)
        with self.assertRaises(ValueError):
            mr.sign_extend(0xFF, 8, 4)                                # target narrower than source
        for from_bits, to_bits in ((0, 8), (-4, 8), (8, 0), (8, -8)):
            with self.assertRaises(ValueError):                       # widths must be positive
                mr.sign_extend(0, from_bits, to_bits)
        with self.assertRaises(TypeError):                            # widths must be integers
            mr.sign_extend(0, 8.0, 16)
        with self.assertRaises(ValueError):
            mr.sign_extend(0x100, 8, 16)                              # pattern wider than 8 bits
        with self.assertRaises(ValueError):
            mr.sign_extend(-1, 8, 16)                                 # patterns are unsigned

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            mr.mac_reference([1, 2, 3], [1, 2])


class TestAccumulator(unittest.TestCase):
    def test_reset_has_priority_over_others(self):
        unit = mr.MacUnit()
        self.assertEqual(unit.cycle(rst_n=False, mac_init=True, mac_enable=True, qx=3, qw=3, corrected_bias=100), 0)
        
    def test_init_has_priority_over_enable(self):
        unit = mr.MacUnit()
        self.assertEqual(unit.cycle(mac_init=True, mac_enable=True, qx=3, qw=3, corrected_bias=7), 7)
        self.assertEqual(unit.cycle(mac_init=False, mac_enable=True, qx=3, qw=3), 16)
        self.assertEqual(unit.cycle(mac_init=False, mac_enable=False, qx=9, qw=9), 16)  # hold

    def test_clear_has_priority_over_enable(self):
        unit = mr.MacUnit()
        self.assertEqual(unit.cycle(mac_clear=True, mac_enable=True, qx=3, qw=3, corrected_bias=7), 0)
        self.assertEqual(unit.cycle(mac_clear=False, mac_enable=True, qx=3, qw=3), 9)
        self.assertEqual(unit.cycle(mac_clear=False, mac_enable=False, qx=9, qw=9), 9)  # hold

    def test_value_holds_after_reset_over_idle_cycles(self):
        unit = mr.MacUnit(record=True)
        self.assertEqual(unit.cycle(mac_init=True, mac_enable=False, corrected_bias=42), 42)
        for _ in range(5):               # data on the inputs must be ignored while idle
            self.assertEqual(
                unit.cycle(mac_init=False, mac_enable=False, qx=200, qw=-100), 42)
        self.assertEqual(unit.trace, [])                  # nothing was accumulated
        self.assertEqual(unit.cycle(mac_init=False, mac_enable=True, qx=2, qw=3), 48)

    def test_initial_value_must_fit_int32(self):
        for bad in (mr.ACC_MAX + 1, mr.ACC_MIN - 1):
            with self.assertRaises(ValueError):
                unit = mr.MacUnit()
                unit.init(corrected_bias=bad)

    def test_int32_boundaries_are_allowed(self):
        unit = mr.MacUnit()
        unit.init(corrected_bias=mr.ACC_MAX - 5)
        self.assertEqual(unit.accumulate(1, 5), mr.ACC_MAX)
        unit = mr.MacUnit()
        unit.init(corrected_bias=mr.ACC_MIN + 5)
        self.assertEqual(unit.accumulate(1, -5), mr.ACC_MIN)

    def test_positive_overflow_raises_and_keeps_state(self):
        unit = mr.MacUnit()
        unit.init(corrected_bias=mr.ACC_MAX)
        with self.assertRaises(mr.AccumulatorOverflowError):
            unit.accumulate(1, 1)
        self.assertEqual(unit.acc, mr.ACC_MAX)

    def test_negative_overflow_raises_and_keeps_state(self):
        unit = mr.MacUnit()
        unit.init(corrected_bias=mr.ACC_MIN)
        with self.assertRaises(mr.AccumulatorOverflowError):
            unit.accumulate(1, -1)
        self.assertEqual(unit.acc, mr.ACC_MIN)

    def test_trace(self):
        unit = mr.MacUnit(record=True)
        unit.run([1, 2, 3], [4, -5, 6], corrected_bias=100)
        self.assertEqual([s.k for s in unit.trace], [0, 1, 2])
        self.assertEqual(unit.trace[-1], mr.MacStep(2, 3, 6, 18, 100 + 4 - 10 + 18))


class TestConvolutionSizes(unittest.TestCase):
    """The two layer sizes of the accelerator: 27 and 144 MACs per output."""

    def test_sizes(self):
        self.assertEqual(mr.K_CONV1, 27)
        self.assertEqual(mr.K_CONV2, 144)

    def test_worst_case_sums_fit_int32(self):
        worst = {"conv1": (874_395, -881_280), "conv2": (4_663_440, -4_700_160)}
        for name, k in CONV_SIZES.items():
            high, low = worst[name]
            self.assertEqual(mr.mac_reference([255] * k, [127] * k), high, name)
            self.assertEqual(mr.mac_reference([255] * k, [-128] * k), low, name)

    def test_random_vectors_match_plain_python(self):
        rng = random.Random(1234)
        for name, k in CONV_SIZES.items():
            for _ in range(300):
                acts = [rng.randint(0, 255) for _ in range(k)]
                weights = [rng.randint(-128, 127) for _ in range(k)]
                init = rng.randint(-10 ** 6, 10 ** 6)
                expected = init + sum(a * w for a, w in zip(acts, weights))
                self.assertEqual(mr.mac_reference(acts, weights, init), expected, name)

    def test_every_partial_sum_matches(self):
        rng = random.Random(99)
        for name, k in CONV_SIZES.items():
            acts = [rng.randint(0, 255) for _ in range(k)]
            weights = [rng.randint(-128, 127) for _ in range(k)]
            unit = mr.MacUnit(record=True)
            unit.run(acts, weights, corrected_bias=-12345)
            running = -12345
            for step, a, w in zip(unit.trace, acts, weights):
                running += a * w
                self.assertEqual(step.acc, running, name)
            self.assertEqual(len(unit.trace), k)

    def test_corrected_bias_equals_zero_point_subtraction(self):
        """sum((Qx - Zx) * Qw) + Qb == sum(Qx * Qw) + (Qb - Zx * sum(Qw))."""
        rng = random.Random(7)
        for name, k in CONV_SIZES.items():
            for _ in range(300):
                zx = rng.randint(0, 255)
                qb = rng.randint(-10 ** 5, 10 ** 5)
                acts = [rng.randint(0, 255) for _ in range(k)]
                weights = [rng.randint(-127, 127) for _ in range(k)]
                expected = qb + sum((a - zx) * w for a, w in zip(acts, weights))
                corrected_bias = qb - zx * sum(weights)
                self.assertEqual(mr.mac_reference(acts, weights, corrected_bias),
                                 expected, name)


if __name__ == "__main__":
    unittest.main()