"""Tests for software/reference/requatize_reference.py.

    python3 verification/tests/test_requantize_reference.py -v
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "software" / "reference"))

from requantize_reference import RequantizeUnit, requantize_value

class TestRequantizeArithmetic(unittest.TestCase):

    def test_rounding_ties_to_even(self):
        # 2.5 -> 2 (nearest even)
        self.assertEqual(
            requantize_value(5, 1, 1, 10),
            12
        )
        # 3.5 -> 4 (nearest even)
        self.assertEqual(
            requantize_value(7, 1, 1, 10),
            14
        )

    def test_upper_clamping(self):
        # Large positive value should saturate at UINT8 maximum.
        self.assertEqual(
            requantize_value(100, 200, 6, 0),
            255
        )

    def test_lower_clamping(self):
        # Negative result should clamp to the output zero point (ReLU).
        self.assertEqual(
            requantize_value(-100, 1, 1, 10),
            10
        )

    def test_zero_point_addition(self):
        self.assertEqual(
            requantize_value(0, 100, 4, 25),
            25
        )

    def test_accumulator_boundaries(self):
        # INT32 minimum and maximum must be accepted.
        self.assertIsInstance(
            requantize_value(-(2**31), 1, 1, 0), int
        )

        self.assertIsInstance(
            requantize_value(2**31 - 1, 1, 1, 0), int
        )

    def test_invalid_accumulator(self):
        with self.assertRaises(ValueError):
            requantize_value(2**31, 1, 1, 0)

        with self.assertRaises(ValueError):
            requantize_value(-(2**31) - 1, 1, 1, 0)

    def test_multiplier_boundaries(self):
        # UINT32 minimum and maximum must be accepted.
        self.assertIsInstance(
            requantize_value(0, 0, 1, 0), int
        )

        self.assertIsInstance(
            requantize_value(0, 2**32 - 1, 1, 0), int
        )

    def test_invalid_multiplier(self):
        with self.assertRaises(ValueError):
            requantize_value(0, -1, 1, 0)

        with self.assertRaises(ValueError):
            requantize_value(0, 2**32, 1, 0)

    def test_shift_boundaries(self):
        self.assertIsInstance(
            requantize_value(0, 1, 1, 0), int
        )

        self.assertIsInstance(
            requantize_value(0, 1, 62, 0), int
        )

    def test_invalid_shift(self):
        with self.assertRaises(ValueError):
            requantize_value(0, 1, 0, 0)

        with self.assertRaises(ValueError):
            requantize_value(0, 1, 63, 0)

    def test_zero_point_boundaries(self):
        self.assertIsInstance(
            requantize_value(0, 1, 1, 0), int
        )

        self.assertIsInstance(
            requantize_value(0, 1, 1, 255), int
        )


    def test_invalid_zero_point(self):
        with self.assertRaises(ValueError):
            requantize_value(0, 1, 1, -1)

        with self.assertRaises(ValueError):
            requantize_value(0, 1, 1, 256)


class TestRequantizeUnit(unittest.TestCase):

    def test_reset(self):
        unit = RequantizeUnit()

        # Apply reset.
        result = unit.cycle(rst_n=False)

        self.assertEqual(result, 0)
        self.assertEqual(unit.result, 0)

    def test_enable_updates_result(self):
        unit = RequantizeUnit()

        result = unit.cycle(
            rst_n=True,
            requantize_enable=True,
            accumulator=5,
            multiplier=1,
            shift=1,
            zero_point=10
        )

        self.assertEqual(result, 12)
        self.assertEqual(unit.result, 12)

    def test_hold_previous_result(self):
        unit = RequantizeUnit()

        # First cycle: calculate and store 12.
        unit.cycle(
            rst_n=True,
            requantize_enable=True,
            accumulator=5,
            multiplier=1,
            shift=1,
            zero_point=10
        )

        # Second cycle: disable, while changing all arithmetic inputs.
        result = unit.cycle(
            rst_n=True,
            requantize_enable=False,
            accumulator=100,
            multiplier=200,
            shift=6,
            zero_point=0
        )

        self.assertEqual(result, 12)
        self.assertEqual(unit.result, 12)

    def test_reset_has_priority_over_enable(self):
        unit = RequantizeUnit()

        # First, store a nonzero result.
        unit.cycle(
            rst_n=True,
            requantize_enable=True,
            accumulator=5,
            multiplier=1,
            shift=1,
            zero_point=10
        )

        # Assert reset and enable simultaneously.
        result = unit.cycle(
            rst_n=False,
            requantize_enable=True,
            accumulator=100,
            multiplier=200,
            shift=6,
            zero_point=0
        )

        self.assertEqual(result, 0)
        self.assertEqual(unit.result, 0)



if __name__ == "__main__":
    unittest.main()