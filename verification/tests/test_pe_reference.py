"""
Tests for software/reference/pe_reference.py.

Verifies both arithmetic-level and cycle-accurate processing element
reference models.

Coverage includes:
- Fixed-point requantization, rounding, and saturation.
- Processing element arithmetic and corrected bias.
- Multiplier normalization.
- Input validation and boundary conditions.
- Sequential MAC operations and accumulator behaviour.
- Requantization register updates and hold behaviour.
- Reset and control-signal priority.

Run:
    python3 verification/tests/test_pe_reference.py -v
"""

import json
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "software" / "reference"))
sys.path.insert(0, str(ROOT / "software" / "quantization"))
import mac_reference as mr  # noqa: E402
import pe_reference as pe  # noqa: E402
import requantize_reference as re
import quant_utils as qu  # noqa: E402

HALF = (2 ** 31, 32)                 # M_int / 2**n = 0.5
PARAMS_PATH = ROOT / "software" / "quantization" / "calibration_params.json"


def normalization_problems(params):
    """List every multiplier in a calibration_params dict that is not normalized."""
    problems = []
    for layer, entry in params["layers"].items():
        for m_int, shift, real in zip(entry["m_int"], entry["shift"], entry["multiplier"]):
            if not 2 ** 31 <= m_int < 2 ** 32:
                problems.append(f"{layer}: M_int {m_int} is outside [2^31, 2^32)")
            if not 1 <= shift <= 62:
                problems.append(f"{layer}: shift {shift} is outside 1..62")
            elif abs(m_int / 2 ** shift / real - 1) >= 2 ** -31:
                problems.append(f"{layer}: M_int/2^n does not match the multiplier {real}")
    return problems


def exact_output(acc, m_int, shift, zy, relu=True):
    """Independent reference: exact rational arithmetic, no shifts or masks."""
    rounded = round(Fraction(acc * m_int, 2 ** shift))      # Fraction rounds half to even
    return min(max(rounded + zy, zy if relu else 0), 255)


def pe_from_acc(acc, m_int, shift, zy, relu=True):
    """Drive the PE with zero MACs, so ACC equals the corrected bias."""
    return pe.pe_reference([], [], acc, m_int, shift, zy, relu)


class TestRequantization(unittest.TestCase):
    def test_hand_checked_example(self):
        """acc = 10 + 2*5 + 3*6 + 4*7 = 66; times 0.5 = 33."""
        result = pe.pe_compute([2, 3, 4], [5, 6, 7], 10, *HALF, output_zero_point=0)
        self.assertEqual(result, pe.PEResult(acc=66, rounded=33, biased=33, output=33))
        result = pe.pe_compute([2, 3, 4], [5, 6, 7], 10, *HALF, output_zero_point=5)
        self.assertEqual(result, pe.PEResult(acc=66, rounded=33, biased=38, output=38))

    def test_rounding_ties_go_to_even(self):
        # acc * 0.5: odd accumulators are exact ties
        expected = {1: 0, 3: 2, 5: 2, 7: 4, 9: 4, 11: 6,
                    -1: 0, -3: -2, -5: -2, -7: -4, -9: -4}
        for acc, rounded in expected.items():
            self.assertEqual(pe.requantize_accumulator(acc, *HALF, 0)[0], rounded, acc)
        # ties with another multiplier: M_int = 3 * 2**30, n = 32 -> M = 0.75
        m_int, shift = 3 * 2 ** 30, 32
        for acc, rounded in {2: 2, 6: 4, 10: 8, -2: -2, -6: -4}.items():   # 1.5, 4.5, 7.5, ...
            self.assertEqual(pe.requantize_accumulator(acc, m_int, shift, 0)[0], rounded, acc)

    def test_zero_point_is_added_after_rounding(self):
        # (rounded, biased, output): the tie 2.5 rounds to 2 first, then Zy = 100 is added
        self.assertEqual(pe.requantize_accumulator(5, *HALF, 100), (2, 102, 102))
        self.assertEqual(pe.requantize_accumulator(7, *HALF, 100), (4, 104, 104))

    def test_relu_lower_clamp_is_the_output_zero_point(self):
        # negative accumulator: real value below 0 -> output equals Zy
        self.assertEqual(pe_from_acc(-2000, *HALF, 0), 0)
        self.assertEqual(pe_from_acc(-2000, *HALF, 20), 20)
        self.assertEqual(pe_from_acc(100, *HALF, 20), 70)      # positive values unaffected
        # without ReLU the lower bound is 0, not Zy
        self.assertEqual(pe_from_acc(-30, *HALF, 20, relu=False), 5)      # -15 + 20
        self.assertEqual(pe_from_acc(-2000, *HALF, 20, relu=False), 0)

    def test_saturation_at_255(self):
        self.assertEqual(pe_from_acc(508, *HALF, 0), 254)
        self.assertEqual(pe_from_acc(510, *HALF, 0), 255)
        self.assertEqual(pe_from_acc(512, *HALF, 0), 255)
        self.assertEqual(pe_from_acc(1_000_000, *HALF, 0), 255)
        self.assertEqual(pe_from_acc(100, *HALF, 255), 255)

    def test_multiplier_is_zero_extended(self):
        """M_int = 0xFFFFFFFF is ~1.0. Sign-extended it would be -1 and flip the result."""
        m_int = 0xFFFFFFFF
        self.assertEqual(pe.requantize_accumulator(-1000, m_int, 32, 0)[0], -1000)
        self.assertEqual(pe.requantize_accumulator(1000, m_int, 32, 0)[0], 1000)

    def test_int32_boundaries(self):
        accs = [mr.ACC_MAX, mr.ACC_MAX - 1, 1, 0, -1, mr.ACC_MIN + 1, mr.ACC_MIN]
        for acc in accs:
            for m_int in (0, 1, 2 ** 31, 2 ** 32 - 1):
                for shift in (1, 31, 32, 62):
                    for zy in (0, 128, 255):
                        for relu in (True, False):
                            self.assertEqual(
                                pe_from_acc(acc, m_int, shift, zy, relu),
                                exact_output(acc, m_int, shift, zy, relu),
                                (acc, m_int, shift, zy, relu))

    def test_random_cases_match_exact_arithmetic(self):
        rng = random.Random(2024)
        for _ in range(30000):
            acc = rng.choice([rng.randint(mr.ACC_MIN, mr.ACC_MAX),
                              rng.randint(-10 ** 6, 10 ** 6)])
            m_int = rng.choice([rng.randint(0, 2 ** 32 - 1), rng.randint(2 ** 31, 2 ** 32 - 1)])
            shift = rng.randint(1, 62)
            zy, relu = rng.randint(0, 255), rng.random() < 0.5
            self.assertEqual(pe_from_acc(acc, m_int, shift, zy, relu),
                             exact_output(acc, m_int, shift, zy, relu),
                             (acc, m_int, shift, zy, relu))

    def test_matches_quant_utils_requantize(self):
        """The PE model and the software quantization pipeline use the same arithmetic."""
        rng = random.Random(5)
        for _ in range(5000):
            acc = rng.randint(-10 ** 7, 10 ** 7)
            m_int = rng.randint(2 ** 31, 2 ** 32 - 1)
            shift = rng.randint(30, 45)
            zy = rng.randint(0, 255)
            self.assertEqual(pe_from_acc(acc, m_int, shift, zy),
                             int(qu.requantize(acc, m_int, shift, zy)))


class TestProcessingElement(unittest.TestCase):
    def test_conv_sized_dot_products(self):
        """Full PE for 27 (Conv1) and 144 (Conv2) MACs against plain-Python arithmetic."""
        rng = random.Random(77)
        for k in (mr.K_CONV1, mr.K_CONV2):
            for _ in range(300):
                zx = rng.randint(0, 255)
                qb = rng.randint(-10 ** 5, 10 ** 5)
                acts = [rng.randint(0, 255) for _ in range(k)]
                weights = [rng.randint(-127, 127) for _ in range(k)]
                real_m = 10 ** rng.uniform(-4, -2)
                m_int, shift = qu.multiplier_to_fixed_point(real_m)
                zy = rng.choice([0, 0, rng.randint(0, 60)])

                acc = qb + sum((a - zx) * w for a, w in zip(acts, weights))
                bias = pe.compute_corrected_bias(qb, weights, zx)
                out = pe.pe_reference(acts, weights, bias, m_int, shift, zy)

                self.assertEqual(out, exact_output(acc, m_int, shift, zy), k)
                # the fixed-point multiplier stays within one level of the real-valued one
                real_out = min(max(round(acc * real_m) + zy, zy), 255)
                self.assertLessEqual(abs(out - real_out), 1, k)

    def test_corrected_bias(self):
        self.assertEqual(pe.compute_corrected_bias(100, [1, -2, 3], 10), 100 - 10 * 2)
        self.assertEqual(pe.compute_corrected_bias(-7, [5, 5], 0), -7)
        with self.assertRaises(ValueError):
            pe.compute_corrected_bias(mr.ACC_MAX + 1, [1], 0)
        with self.assertRaises(ValueError):
            pe.compute_corrected_bias(0, [1], 256)
        with self.assertRaises(ValueError):                 # correction itself overflows INT32
            pe.compute_corrected_bias(mr.ACC_MIN, [127] * 144, 255)

    def test_corrected_bias_validates_every_weight(self):
        self.assertEqual(pe.compute_corrected_bias(0, [127, -128], 1), 1)   # INT8 limits are valid
        for bad in (128, 200, -129):
            with self.assertRaises(ValueError):
                pe.compute_corrected_bias(0, [1, bad, 3], 3)
        with self.assertRaises(TypeError):
            pe.compute_corrected_bias(0, [1.5], 3)

    def test_mac_overflow_propagates(self):
        with self.assertRaises(mr.AccumulatorOverflowError):
            pe.pe_reference([1], [1], mr.ACC_MAX, *HALF, 0)

    def test_parameter_validation(self):
        for bad in (-1, 2 ** 32):
            with self.assertRaises(ValueError):
                pe_from_acc(0, bad, 32, 0)                  # M_int must be UINT32
        for bad in (0, 63, -1):
            with self.assertRaises(ValueError):
                pe_from_acc(0, 2 ** 31, bad, 0)             # shift must be 1..62
        for bad in (-1, 256):
            with self.assertRaises(ValueError):
                pe_from_acc(0, 2 ** 31, 32, bad)            # Zy must be UINT8
        with self.assertRaises(TypeError):
            pe_from_acc(0, 2 ** 31, 32.0, 0)
        with self.assertRaises(ValueError):                 # K mismatch is caught by the MAC
            pe.pe_reference([1, 2], [1], 0, *HALF, 0)


class TestMultiplierNormalization(unittest.TestCase):
    """The architecture uses normalized multipliers: 2**31 <= M_int < 2**32."""

    def test_conversion_always_returns_normalized_values(self):
        rng = random.Random(11)
        for _ in range(20000):
            real = 10 ** rng.uniform(-7, 2)
            m_int, shift = qu.multiplier_to_fixed_point(real)
            self.assertTrue(2 ** 31 <= m_int < 2 ** 32, real)
            self.assertLess(abs(m_int / 2 ** shift / real - 1), 2 ** -31, real)

    def test_conversion_edge_cases(self):
        self.assertEqual(qu.multiplier_to_fixed_point(0.5), (2 ** 31, 32))
        self.assertEqual(qu.multiplier_to_fixed_point(1.0), (2 ** 31, 31))
        # the mantissa rounds up to 2**32: must be renormalized, not returned as 2**32
        self.assertEqual(qu.multiplier_to_fixed_point(1 - 2 ** -40), (2 ** 31, 31))

    def test_checker_flags_unnormalized_multipliers(self):
        good = {"layers": {"x": {"m_int": [2 ** 31], "shift": [32], "multiplier": [0.5]}}}
        small = {"layers": {"x": {"m_int": [2 ** 30], "shift": [31], "multiplier": [0.5]}}}
        zero = {"layers": {"x": {"m_int": [0], "shift": [32], "multiplier": [0.5]}}}
        self.assertEqual(normalization_problems(good), [])
        self.assertTrue(normalization_problems(small))
        self.assertTrue(normalization_problems(zero))

    @unittest.skipUnless(PARAMS_PATH.exists(), "run calibration.py to create calibration_params.json")
    def test_conv1_and_conv2_parameters_are_normalized(self):
        params = json.loads(PARAMS_PATH.read_text())
        self.assertEqual(set(params["layers"]), {"conv1", "conv2"})
        self.assertEqual(normalization_problems(params), [])


class TestProcessingElementCycle(unittest.TestCase):

    def test_reset(self):
        unit = pe.ProcessingElementUnit()

        # Apply reset.
        result = unit.cycle(rst_n=False)

        self.assertEqual(result, 0)
        self.assertEqual(unit.result, 0)

    def test_reset_has_higher_priority(self):
        unit = pe.ProcessingElementUnit()
        result = unit.cycle(
            rst_n=False,
            mac_init=True, 
            mac_enable = True, 
            requantize_enable=True, 
            activation=3, 
            weight=43, 
            corrected_bias=100
            )
        self.assertEqual(result, 0)
        self.assertEqual(unit.accumulator, 0)

    def test_mac_initialization(self):
        unit = pe.ProcessingElementUnit()

        result = unit.cycle(
            mac_init=True,
            corrected_bias=250
        )

        self.assertEqual(unit.accumulator, 250)
        self.assertEqual(unit.result, 0)

    def test_mac_clear(self):
        unit = pe.ProcessingElementUnit()

        unit.cycle(mac_init=True, corrected_bias=250)
        unit.cycle(mac_clear=True)

        self.assertEqual(unit.accumulator, 0)
        self.assertEqual(unit.result, 0)

    def test_mac_accumulation(self):
        unit = pe.ProcessingElementUnit()

        unit.cycle(mac_init=True, corrected_bias=100)

        unit.cycle(
            mac_enable=True,
            activation=10,
            weight=5
        )

        self.assertEqual(unit.accumulator, 150)
        self.assertEqual(unit.result, 0)

    def test_mac_hold(self):
        unit = pe.ProcessingElementUnit()

        unit.cycle(mac_init=True, corrected_bias=100)

        unit.cycle(
            mac_enable=True,
            activation=10,
            weight=5
        )

        unit.cycle()

        self.assertEqual(unit.accumulator, 150)
        self.assertEqual(unit.result, 0)

    def test_requantization(self):
        unit = pe.ProcessingElementUnit()

        unit.cycle(mac_init=True, corrected_bias=150)

        result = unit.cycle(
            requantize_enable=True,
            multiplier=1,
            shift=1,
            zero_point=0
        )

        self.assertEqual(unit.accumulator, 150)
        self.assertEqual(result, 75)

    def test_requantizer_hold(self):
        unit = pe.ProcessingElementUnit()

        unit.cycle(mac_init=True, corrected_bias=150)

        unit.cycle(
            requantize_enable=True,
            multiplier=1,
            shift=1,
            zero_point=0
        )

        unit.cycle()

        self.assertEqual(unit.accumulator, 150)
        self.assertEqual(unit.result, 75)

    def test_mac_init_has_priority(self):
        unit = pe.ProcessingElementUnit()

        unit.cycle(
            mac_init=True,
            mac_clear=True,
            mac_enable=True,
            corrected_bias=200,
            activation=10,
            weight=5
        )

        self.assertEqual(unit.accumulator, 200)

    def test_mac_clear_has_priority(self):
        unit = pe.ProcessingElementUnit()

        unit.cycle(mac_init=True, corrected_bias=100)

        unit.cycle(
            mac_clear=True,
            mac_enable=True,
            activation=10,
            weight=5
        )

        self.assertEqual(unit.accumulator, 0)



if __name__ == "__main__":
    unittest.main()