# MAC Unit Specification

## 1. Overview

The Multiply-Accumulate (MAC) unit performs signed multiplication of an unsigned 8-bit activation and a signed 8-bit weight, followed by accumulation into a 32-bit signed register.

It is a fundamental computational unit of the Efficient Neural Network Inference Accelerator.

The MAC supports one multiplication and accumulation per enabled clock cycle.

## 2. Interface Specification

| Signal | Direction | Width | Description |
|---|---|---:|---|
| clk | Input | 1 bit | Clock |
| rst_n | Input | 1 bit | Active-low synchronous reset |
| enable | Input | 1 bit | Enables accumulation |
| clear | Input | 1 bit | Clears accumulator |
| activation | Input | 8 bits | Unsigned activation |
| weight | Input | 8 bits | Signed weight |
| accumulator | Output | 32 bits | Signed accumulated result |

## 3. Arithmetic Architecture

The MAC performs:

\[
ACC_{next}=ACC_{current}+(Activation\times Weight)
\]

Operand representations:

- Activation: UINT8
- Weight: INT8
- Extended activation: signed 9-bit
- Intermediate product: signed 17-bit
- Accumulator: signed 32-bit

The activation is zero-extended to 9 bits and interpreted as a signed value before multiplication. This preserves the complete UINT8 range while allowing signed multiplication with the weight.

The product is sign-extended to 32 bits before accumulation.

## 4. Sequential Behavior

The MAC uses a positive-edge-triggered sequential block with synchronous active-low reset.

The control priority is:

1. Reset: Clear accumulator to zero.
2. Clear: Clear accumulator to zero.
3. Enable: Add the current product to the accumulator.
4. Otherwise: Retain the previous accumulator value.

When clear and enable are asserted simultaneously, clear takes priority.

## 5. Timing Behavior

The MAC contains a combinational multiplier and a sequential accumulator.

A new multiplication can be accumulated on every enabled clock cycle.

The accumulator retains its value when enable is inactive, allowing accumulation to pause and resume.

## 6. Verification Requirements

The following behaviors must be verified:

- Synchronous active-low reset.
- Accumulator clearing.
- Enable-controlled accumulation.
- Accumulator hold behavior.
- Clear and enable asserted simultaneously.
- Positive and negative multiplication.
- Minimum and maximum operand values.
- Correct sign extension.
- Accumulation over multiple clock cycles.

## 7. Implementation Status

Initial SystemVerilog implementation completed on December 14, 2026.

Compilation using Icarus Verilog with SystemVerilog 2012 support completed without warnings.

Simulation and functional verification are pending.