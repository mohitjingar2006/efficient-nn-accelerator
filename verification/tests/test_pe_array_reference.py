import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/ "software" / "reference"))

from pe_array_reference import PEArrayUnit

class TestPEArrayUnit(unittest.TestCase):
    def test_reset(self):
        unit = PEArrayUnit()
        # apply reset
        result = unit.cycle(rst_n=False)
        self.assertEqual(result,[
            [0 for _ in range(unit.num_channels)]
            for _ in range(unit.num_spatial)
        ] )
        self.assertEqual(unit.result,[
            [0 for _ in range(unit.num_channels)]
            for _ in range(unit.num_spatial)
        ] )
        self.assertEqual(unit.accumulator, [
                [0 for _ in range(unit.num_channels)]
                for _ in range(unit.num_spatial)
            ]
        )

    def test_reset_has_higher_priority(self):
        unit = PEArrayUnit()
        unit.cycle(mac_init=True, mac_enable=True, activation = [10, 20, 30, 40], weight=[2, 3, 4, 5], corrected_bias=[120, 130, 140, 150])
        unit.cycle(requantize_enable=True, multiplier=[1, 2, 3, 4], shift=[1, 1, 1, 1])
        unit.cycle(rst_n=False,requantize_enable=True, multiplier=[1, 2, 3, 4], shift=[1, 1, 1, 1])
        self.assertEqual(unit.accumulator, [
            [0 for _ in range(unit.num_channels)]
            for _ in range(unit.num_spatial)
        ])
        self.assertEqual(unit.result, [
            [0 for _ in range(unit.num_channels)]
            for _ in range(unit.num_spatial)
        ])

    # MAC operation tests
    def test_mac_init_loads_bias(self):
        unit = PEArrayUnit()
        bias = [120, 130, 140, 150]

        unit.cycle(mac_init=True, corrected_bias=bias)

        expected = [
            [bias[j] for j in range(unit.num_channels)]
            for i in range(unit.num_spatial)
        ]

        self.assertEqual(unit.accumulator, expected)

    def test_mac_enable_accumulates_products(self):
        unit = PEArrayUnit()
        bias = [10, 20, 30, 40]
        activation = [1, 2, 3, 4]
        weight = [2, 3, 4, 5]

        unit.cycle(mac_init=True, corrected_bias=bias)

        unit.cycle(
            mac_enable=True,
            activation=activation,
            weight=weight
        )

        expected = [
            [
                bias[j] + activation[i] * weight[j]
                for j in range(unit.num_channels)
            ]
            for i in range(unit.num_spatial)
        ]

        self.assertEqual(unit.accumulator, expected)

    def test_mac_clear_has_priority_over_enable(self):
        unit = PEArrayUnit()

        unit.cycle(mac_init=True, corrected_bias=[10, 20, 30, 40])

        unit.cycle(
            mac_clear=True,
            mac_enable=True,
            activation=[2, 3, 4, 5],
            weight=[2, 3, 4, 5]
        )

        expected = [
            [0 for _ in range(unit.num_channels)]
            for _ in range(unit.num_spatial)
        ]

        self.assertEqual(unit.accumulator, expected)

    def test_mac_init_has_priority_over_clear_and_enable(self):
        unit = PEArrayUnit()
        bias = [100, 200, 300, 400]

        unit.cycle(
            mac_init=True,
            mac_clear=True,
            mac_enable=True,
            corrected_bias=bias,
            activation=[2, 3, 4, 5],
            weight=[2, 3, 4, 5]
        )

        expected = [
            [bias[j] for j in range(unit.num_channels)]
            for i in range(unit.num_spatial)
        ]

        self.assertEqual(unit.accumulator, expected)

    def test_mac_hold(self):
        unit = PEArrayUnit()
        bias = [10, 20, 30, 40]

        unit.cycle(mac_init=True, corrected_bias=bias)

        previous_accumulator = unit.accumulator

        unit.cycle(
            activation=[2, 3, 4, 5],
            weight=[5, 4, 3, 2]
        )

        self.assertEqual(unit.accumulator, previous_accumulator)

    # Requantization tests

    def test_requantize_enable(self):
        unit = PEArrayUnit()
        bias = [20, 40, 60, 80]

        unit.cycle(mac_init=True, corrected_bias=bias)

        unit.cycle(
            requantize_enable=True,
            multiplier=[1, 1, 1, 1],
            shift=[1, 1, 1, 1],
            zero_point=0
        )

        expected = [
            [10, 20, 30, 40]
            for _ in range(unit.num_spatial)
        ]

        self.assertEqual(unit.result, expected)

    def test_requantizer_hold(self):
        unit = PEArrayUnit()
        bias = [20, 40, 60, 80]

        unit.cycle(mac_init=True, corrected_bias=bias)

        unit.cycle(
            requantize_enable=True,
            multiplier=[1, 1, 1, 1],
            shift=[1, 1, 1, 1]
        )

        previous_result = unit.result

        unit.cycle(
            multiplier=[100, 200, 300, 400],
            shift=[2, 2, 2, 2]
        )

        self.assertEqual(unit.result, previous_result)

    # Input dimension validation tests

    def test_invalid_input_dimensions(self):
        unit = PEArrayUnit()

        invalid_inputs = [
            {"corrected_bias": [1, 2]},
            {"activation": [1, 2]},
            {"weight": [1, 2]},
            {"multiplier": [1, 2]},
            {"shift": [1, 2]}
        ]

        for inputs in invalid_inputs:
            with self.subTest(inputs=inputs):
                with self.assertRaises(ValueError):
                    unit.cycle(**inputs)



if __name__ == "__main__":
    unittest.main()