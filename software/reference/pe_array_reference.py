"""
Python reference model for the PE array
(the software model for rtl/pe_array.sv).

Models a configurable two-dimensional array of Processing Elements (PEs).
Each PE maintains independent accumulator and requantization state.

The array uses:
- Spatial dimension: Each row receives a separate activation.
- Channel dimension: Each column receives its own weight, corrected bias,
  multiplier, and shift value.
- Shared control signals: Reset, MAC controls, and requantization enable.
- Shared zero point: Applied across all PEs.

Each PE performs its MAC and requantization operations independently.
The model supports configurable spatial and channel dimensions.

The signals requantize_enable and mac_enable are never asserted together.

The cycle() method models one clock cycle across the entire PE array.

Run the corresponding unit tests:
    python3 verification/tests/test_pe_array_reference.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents))
from pe_reference import ProcessingElementUnit


NUM_CHANNELS = 4
NUM_SPATIAL = 4

class PEArrayUnit:

    def __init__(self, num_spatial=4, num_channels=4):

        self.num_spatial = num_spatial
        self.num_channels = num_channels

        self.pes = [
            [ProcessingElementUnit() for i in range(num_channels)]
            for j in range(num_spatial)
        ]


    @property
    def accumulator(self):
        return [
            [self.pes[i][j].accumulator for j in range(self.num_channels)]
            for i in range(self.num_spatial)
        ]

    @property
    def result(self):
        return [
            [self.pes[i][j].result for j in range(self.num_channels)]
            for i in range(self.num_spatial)
        ]

    def cycle(
        self,
        rst_n=True,
        mac_init=False,
        mac_clear=False,
        mac_enable=False,
        corrected_bias=None,
        activation=None,
        weight=None,
        requantize_enable=False,
        multiplier=None,
        shift=None,
        zero_point=0
    ):

        if corrected_bias is None:
            corrected_bias = [0]*self.num_channels
        if activation is None:
            activation = [0]*self.num_spatial
        if weight is None:
            weight = [0]*self.num_channels
        if multiplier is None:
            multiplier = [0]*self.num_channels
        if shift is None:
            shift = [1]*self.num_channels

        if len(corrected_bias) != self.num_channels:
            raise ValueError(f"There should be {self.num_channels} elements in corrected_bias")
        if len(activation) != self.num_spatial:
            raise ValueError(f"There should be {self.num_spatial} elements in activation")
        if len(weight) != self.num_channels:
            raise ValueError(f"There should be {self.num_channels} elements in weight")
        if len(multiplier) != self.num_channels:
            raise ValueError(f"There should be {self.num_channels} elements in multiplier")
        if len(shift) != self.num_channels:
            raise ValueError(f"There should be {self.num_channels} elements in shift")
        
        for i in range(self.num_spatial):
            for j in range(self.num_channels):
                self.pes[i][j].cycle(
                    rst_n=rst_n,
                    mac_init=mac_init,
                    mac_clear=mac_clear,
                    mac_enable=mac_enable,
                    corrected_bias=corrected_bias[j],
                    activation=activation[i],
                    weight=weight[j],
                    requantize_enable=requantize_enable,
                    multiplier=multiplier[j],
                    shift=shift[j],
                    zero_point=zero_point 
                )

        return self.result