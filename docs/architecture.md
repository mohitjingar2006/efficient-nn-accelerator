# Efficient Neural Network Inference Accelerator
## Hardware Architecture Specification

**Status:** Architecture freeze — initial implementation  
**Target:** Quantized CNN inference accelerator  
**Primary objective:** Design and implement a parameterized, verifiable hardware accelerator for convolution operations using SystemVerilog, followed by synthesis, timing analysis and physical design.

---

# 1. Project Overview

This project implements a hardware accelerator for efficient neural network inference, initially targeting the convolution layers of a CIFAR-10 CNN.

The design follows a quantized inference approach:

- Activations: UINT8 affine quantization.
- Weights: INT8 symmetric, per-output-channel quantization.
- Biases: INT32.
- Accumulation: INT32.
- Outputs: UINT8.
- Activation function: ReLU.
- Requantization: Fixed-point integer multiplication and rounding.

The initial hardware implementation focuses on convolution computation. The fully connected layer remains outside the current hardware accelerator scope.

The development flow is:

1. Develop and validate a Python quantized reference model.
2. Finalize the hardware architecture and dataflow.
3. Implement processing elements (PEs) in SystemVerilog.
4. Implement buffers, address generation and control logic.
5. Verify the RTL against Python-generated golden test vectors.
6. Synthesize using Yosys.
7. Perform timing analysis using OpenSTA.
8. Proceed towards RTL-to-GDSII using an appropriate physical-design flow.

---

# 2. Supported Convolution Configuration

The architecture is designed around the following initial CNN configuration.

| Parameter | Conv1 | Conv2 |
|---|---:|---:|
| Input channels | 3 | 16 |
| Output channels | 16 | 32 |
| Kernel size | 3 × 3 | 3 × 3 |
| MAC operations per output | 27 | 144 |
| Weight precision | INT8 | INT8 |
| Activation precision | UINT8 | UINT8 |
| Accumulator precision | INT32 | INT32 |

The architecture should support both layers using configurable parameters.

Important parameters include:

- `CIN`: Number of input channels.
- `COUT`: Number of output channels.
- `K`: Total reduction dimension.
- `HOUT`, `WOUT`: Output feature-map dimensions.
- `NUM_OC_GROUPS`: Number of output-channel groups.
- `NUM_TILES`: Number of spatial tiles.

The reduction dimension is:

\[
K=C_{in}\times K_h\times K_w
\]

For the current 3 × 3 convolution, $K=9C_{in}$, so:

- Conv1: $K=27$
- Conv2: $K=144$

---

# 3. Processing Element Architecture

## 3.1 PE Organisation

The accelerator contains 16 processing elements arranged as $4$ spatial positions $\times$ $4$ output channels.

This corresponds to a 2 × 2 spatial tile and four output channels processed in parallel.

Each PE computes one output element.

| Property | Configuration |
|---|---|
| Number of PEs | 16 |
| Spatial parallelism | 4 |
| Output-channel parallelism | 4 |
| Multipliers per PE | 1 |
| Accumulators per PE | 1 |
| Accumulator precision | INT32 |
| Requantization units per PE | 1 |
| Output registers per PE | 1 × UINT8 |

Each PE contains:

1. Multiplier.
2. Product sign-extension logic.
3. INT32 accumulator.
4. Requantization datapath.
5. UINT8 output register.

The initial implementation uses local arithmetic resources per PE rather than sharing multipliers or requantization units.

This provides a straightforward datapath and simplifies control and verification.

## 3.2 Data Broadcasting

The PE array uses two-dimensional broadcasting.

- Activations are broadcast across output-channel columns.
- Weights are broadcast across spatial-position rows.

For a given MAC index \(k\):

- Four activation values are supplied, one for each spatial position.
- Four weight values are supplied, one for each output channel.

Each PE receives the activation and weight corresponding to its spatial position and output channel.

For example:

\[
PE_{p,c}:
ACC_{p,c}\leftarrow ACC_{p,c}+A_{p,k}\times W_{c,k}
\]

where:

- \(p\) identifies one of four spatial positions.
- \(c\) identifies one of four output channels.
- \(k\) identifies the current MAC index.

All 16 PEs operate in lockstep.

A common MAC counter is used for the entire array.

---

# 4. Data Layout and Buffer Organisation

## 4.1 Logical Tensor Layout

The logical activation and output tensor layout is NHWC, i.e. $[N,H,W,C]$.

The dimensions are ordered as:

- Batch.
- Height.
- Width.
- Channels.

This layout makes channel-oriented output grouping natural.

The physical buffer organisation is designed around the PE array rather than requiring the entire tensor to be stored as one flat memory structure.

## 4.2 Activation Buffers

Four activation banks are used per buffer set.

Each bank corresponds to one spatial position in the current 2 × 2 output tile.

| Activation bank | Spatial position |
|---|---|
| A0 | P0 |
| A1 | P1 |
| A2 | P2 |
| A3 | P3 |

Each bank stores the activation values required to compute its corresponding output position.

For Conv2, $K=144$, so each activation bank requires $144\times8=1152$ bits (144 bytes).

Four banks require $4\times144=576$ bytes.

Two complete activation buffer sets are implemented for double buffering, so the total activation storage is $2\times4\times144=1152$ bytes.

## 4.3 Weight Buffers

Four weight banks are used per buffer set.

Each bank corresponds to one output channel in the current four-channel group.

| Weight bank | Output channel |
|---|---|
| W0 | First channel in group |
| W1 | Second channel in group |
| W2 | Third channel in group |
| W3 | Fourth channel in group |

Each weight bank stores the complete reduction dimension for its corresponding output channel.

For Conv2, each weight bank requires $144\times8=1152$ bits (144 bytes).

Four banks require $4\times144=576$ bytes.

Two weight buffer sets are implemented, so the total weight storage is $2\times4\times144=1152$ bytes.

## 4.4 Total Buffer Capacity

| Buffer | Storage |
|---|---:|
| Activation buffer set 0 | 576 bytes |
| Activation buffer set 1 | 576 bytes |
| Weight buffer set 0 | 576 bytes |
| Weight buffer set 1 | 576 bytes |
| **Total** | **2304 bytes (2.25 KiB)** |

The banks are sized for Conv2, which has the largest reduction dimension in the current model.

Conv1 uses only 27 entries per bank.

These are logical storage requirements. The final physical memory implementation and any additional memory overhead will be determined during synthesis and physical design.

---

# 5. Memory Ordering

The activation and weight banks use the same reduction-index ordering.

For a convolution with input channel $c$, kernel row $r$ and kernel column $s$:

\[
k=(c\times K_h+r)\times K_w+s
\]

For a 3 × 3 kernel this becomes $k=(c\times3+r)\times3+s$, where $0\leq c<C_{in}$, $0\leq r<3$ and $0\leq s<3$.

The resulting indices are:

- Conv1: 0–26.
- Conv2: 0–143.

For Conv2, the final element is $(c,r,s)=(15,2,2)$, which corresponds to $k=143$.

This ordering allows the activation and weight banks to use one common MAC index.

---

# 6. Dataflow and Scheduling

## 6.1 Scheduling Strategy

The architecture uses an activation-stationary scheduling strategy.

The primary objective is to reuse the loaded activation tile across all output-channel groups before replacing it with another spatial tile.

The execution order is:

1. Load activations for one 2 × 2 spatial tile.
2. Load weights for the first output-channel group.
3. Compute the group.
4. Requantize the outputs.
5. Write back the outputs.
6. Process the next output-channel group using the same activation data.
7. Continue until all output-channel groups are complete.
8. Load or activate the next spatial tile.

This avoids repeatedly loading the same activation tile for different output-channel groups.

## 6.2 Tile Organisation

A spatial tile contains four output positions, $P_0,P_1,P_2,P_3$.

Each output-channel group contains four output channels, $C_0,C_1,C_2,C_3$.

The PE array therefore computes $4\times4=16$ output elements simultaneously.

The number of output-channel groups is:

\[
NUM\_OC\_GROUPS=
\left\lceil\frac{C_{out}}{4}\right\rceil
\]

The number of spatial tiles is:

\[
NUM\_TILES=
\left\lceil\frac{H_{out}}{2}\right\rceil
\times
\left\lceil\frac{W_{out}}{2}\right\rceil
\]

## 6.3 Computation Order

The nested execution order is:

```text
for each spatial_tile:

    load activations for spatial_tile

    for each output_channel_group:

        load weights if not already resident

        initialise accumulators

        for k = 0 to K-1:

            execute MAC across all 16 PEs

        requantize all valid outputs

        write back all valid outputs
```

Activation data remains resident while all output-channel groups for the current spatial tile are processed.

## 6.4 Sliding-Window Reuse

The first implementation does not implement additional sliding-window reuse between neighbouring output positions.

Each spatial position independently loads its complete convolution window.

For a 2 × 2 output tile and a 3 × 3 kernel with one input channel, $4\times9=36$ activation values are loaded.

This is intentionally retained in the first implementation to simplify:

- Address generation.
- Buffer organisation.
- Control logic.
- Verification.

More advanced activation reuse can be considered after the baseline implementation is working.

---

# 7. Double Buffering

Both activation and weight storage use double buffering.

However, their switching schedules are independent because activations and weights have different reuse patterns.

Two selectors are maintained:

```systemverilog
logic active_activation_buffer;
logic active_weight_buffer;
```

## 7.1 Activation Buffer Switching

The active activation buffer retains the current spatial tile throughout all its output-channel groups.

While the PEs use the active activation buffer, the activation loader can load the next spatial tile into the inactive buffer.

The activation buffer switches only after all output-channel groups for the current spatial tile have completed writeback.

Example:

| Current computation | Active activation buffer | Inactive activation buffer |
|---|---|---|
| Tile T0 | A0: T0 | Load T1 into A1 |
| Tile T1 | A1: T1 | Load T2 into A0 |
| Tile T2 | A0: T2 | Load T3 into A1 |
| Tile T3 | A1: T3 | Available |

## 7.2 Weight Buffer Switching

The weight buffers hold output-channel groups.

The inactive weight buffer can load the next required output-channel group while the active buffer supplies weights to the PEs.

The weight buffer switches after the current group's writeback completes and the next required group is ready.

Example for Conv2:

| Current group | Active buffer | Prefetch |
|---|---|---|
| G0 | W0 | G1 into W1 |
| G1 | W1 | G2 into W0 |
| G2 | W0 | G3 into W1 |
| G3 | W1 | G4 into W0 |
| G4 | W0 | G5 into W1 |
| G5 | W1 | G6 into W0 |
| G6 | W0 | G7 into W1 |
| G7 | W1 | Next tile's G0 into W0 |

The same weight groups are required for every spatial tile.

With only two weight buffer sets, all eight Conv2 groups cannot remain resident simultaneously. Therefore, groups will generally need to be loaded again for subsequent spatial tiles.

## 7.3 Weight Buffer Tags

Each weight buffer maintains metadata:

| Field | Purpose |
|---|---|
| `valid` | Indicates whether the stored group is usable |
| `group_tag` | Identifies the output-channel group stored |
| `load_busy` | Indicates whether the buffer is currently being loaded |

When a group is requested:

1. Check both buffer tags.
2. If the requested group is already present and valid, reuse it.
3. Otherwise, load it into the inactive buffer.
4. Update its tag and valid status only after loading completes.
5. Never overwrite the buffer currently being used by the PEs.

The first implementation uses a simple one-group-ahead prefetch policy rather than a sophisticated replacement algorithm.

---

# 8. Loading and Prefetch Control

Activation and weight loading are implemented independently.

The activation loader controls activation-bank writes.

The weight loader controls weight-bank writes.

Both can operate concurrently when their respective memory interfaces permit it.

At the top level, a single combined completion signal is used:

```systemverilog
assign load_done =
    activation_load_done &&
    weight_load_done;
```

Computation begins only after both required datasets are available.

The inactive activation and weight buffers can be loaded during computation, requantization and writeback, provided they are not being accessed by another operation.

## 8.1 Buffer Readiness

A completion pulse alone is not sufficient to indicate that a buffer remains ready.

Therefore, buffer readiness is maintained using stored valid status.

Conceptually:

```systemverilog
if (activation_load_done)
    activation_buffer_ready[load_buffer] <= 1'b1;

if (activation_buffer_consumed)
    activation_buffer_ready[active_buffer] <= 1'b0;
```

The weight buffers use corresponding readiness and tag information.

A computation may start only when:

- The required activation tile is ready.
- The required weight group is ready.
- Their metadata matches the requested computation.

Double buffering permits loading and computation to overlap, but does not guarantee that loading always finishes before computation. The controller must wait when necessary.

---

# 9. Arithmetic Architecture

## 9.1 Quantized MAC Operation

The quantized convolution operation is:

\[
ACC=Q_b+\sum_{k=0}^{K-1}(Q_x-Z_x)Q_w
\]

where:

- \(Q_x\): UINT8 activation.
- \(Z_x\): Activation zero point.
- \(Q_w\): INT8 weight.
- \(Q_b\): INT32 quantized bias.

Expanding the equation:

\[
ACC=Q_b+\sum_{k=0}^{K-1}Q_xQ_w
-Z_x\sum_{k=0}^{K-1}Q_w
\]

Define the weight sum and the zero-point correction:

\[
W_{sum}=\sum_{k=0}^{K-1}Q_w,\qquad C=-Z_xW_{sum}
\]

Then the initial accumulator value is $ACC_0=Q_b+C$, and:

\[
ACC=ACC_0+\sum_{k=0}^{K-1}Q_xQ_w
\]

The first implementation uses precomputed corrected bias values.

The corrected bias is calculated in software from:

- Quantized bias.
- Activation zero point.
- Quantized weights.

This avoids implementing a dedicated zero-point correction multiplier in the repeated MAC datapath.

The correction is calculated over the complete reduction dimension, including all input channels and kernel positions.

Each output channel has its own corrected bias. It is shared across the four spatial PEs processing that output channel.

## 9.2 Multiplier and Product Width

Activation precision is $Q_x\in[0,255]$ and weight precision is $Q_w\in[-128,127]$.

The product is $P=Q_xQ_w$, with:

- Maximum: $255\times127=32385$
- Minimum: $255\times(-128)=-32640$

The product is represented using signed INT16.

The product must be sign-extended before INT32 accumulation.

Conceptual SystemVerilog:

```systemverilog
logic signed [15:0] product;
logic signed [31:0] product_extended;
logic signed [31:0] accumulator;

assign product_extended =
    {{16{product[15]}}, product};

always_ff @(posedge clk) begin
    if (acc_clear)
        accumulator <= corrected_bias;
    else if (mac_enable)
        accumulator <= accumulator + product_extended;
end
```

The final RTL must explicitly define signedness and expression widths.

The priority of accumulator clearing over MAC enable must also be defined.

## 9.3 Accumulator Precision

INT32 is selected for the accumulator.

Although smaller widths may be sufficient for individual configurations, INT32 provides a more scalable implementation and matches conventional quantized inference arithmetic.

Theoretical accumulator bounds have been calculated for the current model.

The Python reference must include assertions that ensure the calculated accumulator values remain within signed INT32 range.

The hardware implementation must not silently overflow.

---

# 10. Requantization Architecture

Each PE contains its own requantization unit.

The real multiplier for output channel \(j\) is:

\[
M_j=\frac{S_xS_{w,j}}{S_y}
\]

The multiplier is represented in fixed-point form:

\[
M_j\approx\frac{M_{int,j}}{2^{n_j}}
\]

where:

- \(M_{int,j}\) is an unsigned 32-bit integer.
- \(n_j\) is a shift value stored in a 6-bit field.
- Supported shift range: 1–62.

Each output channel has its own multiplier and shift because weights use per-output-channel quantization.

The parameters are shared across the four spatial PEs processing that output channel.

Therefore, for one four-channel output group, four multiplier/shift pairs are required.

## 10.1 Requantization Sequence

The frozen operation is:

\[
\begin{aligned}
T &= RNE\left(\frac{ACC\times M_{int}}{2^n}\right)\\
Q_y &= T+Z_y\\
Q_{out} &= clip(Q_y,0,255)
\end{aligned}
\]

Here, RNE means round to nearest, ties to even.

For ReLU, the lower clamp becomes $Z_y$: $Q_{out}=clip(Q_y,Z_y,255)$.

The zero point is added after rounding.

The operation order must not be changed.

## 10.2 Arithmetic Width

The accumulator is signed INT32.

The multiplier is unsigned UINT32.

Their multiplication must be performed with correct signedness and a sufficiently wide intermediate result.

The complete signed 32-bit accumulator × unsigned 32-bit multiplier product fits within signed INT64.

The RTL must zero-extend the unsigned multiplier rather than sign-extending it.

The fixed-point reference implementation has been tested against a high-precision arithmetic reference, including:

- Positive and negative accumulators.
- INT32 boundary values.
- Different shift values.
- Rounding ties.
- Output saturation.
- ReLU lower-bound behaviour.

The fixed-point integer representation is the hardware golden reference. Minor differences from the original floating-point multiplier can occur due to fixed-point approximation.

---

# 11. Output Storage and Writeback

Each PE has a separate UINT8 output register.

The four spatial positions are organised into four output banks.

Each output bank corresponds to one spatial position.

For a group of four output channels, each bank receives four UINT8 values.

Thus, each bank writes $4\times8=32$ bits. All four output banks can write simultaneously, so the total writeback width is $4\times32=128$ bits.

The output-channel group determines which channel positions are written.

For example, with eight output channels:

- Group G0 writes channels 0–3.
- Group G1 writes channels 4–7.

The logical output tensor layout remains NHWC.

The output-bank organisation is a physical parallel staging arrangement: each bank collects the channel values for one spatial position.

The exact mapping from each bank's local address and tile coordinates to the final logical NHWC output address must be implemented consistently in the address-generation logic.

This mapping will be verified with output-address test vectors before top-level RTL integration.

---

# 12. Controller Architecture

## 12.1 Main FSM

The main controller uses the following states:

| State | Responsibility |
|---|---|
| `IDLE` | Wait for a start request |
| `LOAD` | Load the initial activation tile and weight group |
| `COMPUTE` | Execute MAC operations |
| `REQUANTIZE` | Produce UINT8 output values |
| `WRITEBACK` | Write valid PE outputs to output storage |
| `SWITCH` | Advance computation and select the next required buffers |
| `DONE` | Signal completion of the convolution layer |

The activation and weight loaders operate independently of the main FSM.

This permits prefetching while the main controller is processing the current tile.

## 12.2 FSM Transitions

| Current state | Condition | Next state |
|---|---|---|
| IDLE | `start` | LOAD |
| LOAD | `load_done` | COMPUTE |
| COMPUTE | `compute_done` | REQUANTIZE |
| REQUANTIZE | `requantize_done` | WRITEBACK |
| WRITEBACK | `writeback_done` | SWITCH |
| SWITCH | More work and required buffers ready | COMPUTE |
| SWITCH | More work but buffers not ready | SWITCH |
| SWITCH | No more work | DONE |
| DONE | Reset or new transaction | IDLE |

The `SWITCH` state waits for the next required buffers if prefetching has not completed.

It does not return to the initial `LOAD` state for every subsequent tile.

The buffer selectors are updated only when the relevant next buffer is ready and the current data is no longer needed.

## 12.3 Separate Loader Control

The architecture has three logically independent control components:

1. Main computation controller.
2. Activation loader.
3. Weight loader.

The main controller coordinates computation and writeback.

The loaders control their own buffer writes and completion status.

This separation keeps the initial implementation modular and easier to verify.

---

# 13. Counters and Address Generation

The main controller maintains the following computation counters:

| Counter | Purpose |
|---|---|
| `tile_row_idx` | Current spatial tile row |
| `tile_col_idx` | Current spatial tile column |
| `oc_group_idx` | Current output-channel group |
| `mac_index` | Current reduction index |

The spatial tile counters advance in row-major order.

## 13.1 MAC Counter

The MAC counter ranges from $0$ to $K-1$:

- Conv1: $0$ to $26$
- Conv2: $0$ to $143$

The counter:

- Resets when a new computation begins.
- Increments only when a MAC operation is accepted.
- Does not increment during stalls.
- Terminates after the final MAC operation has been accepted.

The final accumulator update must complete before requantization starts.

Any multiplier or accumulator pipeline latency must be included in the `compute_done` timing.

## 13.2 Output-Channel Group Counter

The output-channel group counter ranges from $0$ to $NUM\_OC\_GROUPS-1$.

It advances only after successful writeback of the current group.

When the final group completes:

- Reset `oc_group_idx` to zero.
- Advance the spatial tile.
- Switch to the next activation tile if available.

## 13.3 Spatial Tile Counters

The spatial tile counters advance after all output-channel groups for the current tile have completed.

The tile column counter increments first.

When the final tile column is reached:

- Reset the column counter.
- Increment the row counter.

After the final spatial tile and final output-channel group, the controller enters `DONE`.

## 13.4 Counter Widths

For a counter with \(N\) possible values:

\[
W=\lceil\log_2(N)\rceil
\]

Use a minimum width of one bit for parameters with only one possible value.

Conceptual SystemVerilog:

```systemverilog
localparam int MAC_W =
    (K <= 1) ? 1 : $clog2(K);

localparam int OC_GROUP_W =
    (NUM_OC_GROUPS <= 1) ? 1 : $clog2(NUM_OC_GROUPS);
```

Tile-counter widths are derived similarly.

---

# 14. Buffer Readiness and Handshakes

The following logical signals are required:

| Signal | Purpose |
|---|---|
| `load_start` | Start a loading transaction |
| `activation_load_done` | Activation loader completion |
| `weight_load_done` | Weight loader completion |
| `load_done` | Combined loading completion |
| `compute_start` | Start PE computation |
| `compute_done` | All MAC operations completed |
| `requantize_done` | All valid PE outputs requantized |
| `writeback_done` | All valid output writes completed |
| `activation_buffer_ready` | Required activation data available |
| `weight_buffer_ready` | Required weight data available |
| `layer_done` | Entire layer computation completed |

The loader completion signals may be one-cycle pulses.

Buffer readiness is maintained as stored status so that the controller cannot miss a completion event.

The controller must verify both buffer validity and buffer metadata before starting a computation.

---

# 15. Handling Incomplete Tiles and Channel Groups

The architecture should not assume that all output dimensions are divisible by two or that output channels are divisible by four.

For odd output feature-map dimensions, the final spatial tile may contain invalid positions.

For output-channel counts not divisible by four, the final output-channel group may contain invalid channels.

Valid masks are required.

Invalid positions and channels must:

- Not generate meaningful output writes.
- Not be treated as valid computation results.
- Not corrupt neighbouring output locations.

For the current Conv2 verification example, the output feature map is 4 × 4 and the output-channel count is 32, so all positions and channels are valid.

---

# 16. Example: Conv2 Schedule Verification

Consider:

| Parameter | Value |
|---|---:|
| Output feature map | 4 × 4 |
| Output channels | 32 |
| Input channels | 16 |
| Kernel | 3 × 3 |
| Spatial tile | 2 × 2 |
| Output-channel group size | 4 |
| Spatial tiles | 4 |
| Output-channel groups | 8 |
| MAC operations per output | 144 |

The four spatial tiles are:

| Tile | Output positions |
|---|---|
| T0 | (0,0), (0,1), (1,0), (1,1) |
| T1 | (0,2), (0,3), (1,2), (1,3) |
| T2 | (2,0), (2,1), (3,0), (3,1) |
| T3 | (2,2), (2,3), (3,2), (3,3) |

The output-channel groups are:

- G0: channels 0–3.
- G1: channels 4–7.
- G2: channels 8–11.
- G3: channels 12–15.
- G4: channels 16–19.
- G5: channels 20–23.
- G6: channels 24–27.
- G7: channels 28–31.

The execution order is:

```text
T0:
    G0 -> G1 -> G2 -> G3 -> G4 -> G5 -> G6 -> G7

T1:
    G0 -> G1 -> G2 -> G3 -> G4 -> G5 -> G6 -> G7

T2:
    G0 -> G1 -> G2 -> G3 -> G4 -> G5 -> G6 -> G7

T3:
    G0 -> G1 -> G2 -> G3 -> G4 -> G5 -> G6 -> G7
```

For every spatial tile:

- Activations remain resident across all eight output-channel groups.
- Weight groups are streamed through two buffers.
- The next weight group is prefetched into the inactive buffer.
- The next spatial tile's activations are prefetched into the inactive activation buffer.

The weight buffers cannot retain all eight groups simultaneously, so weight groups are generally loaded again for subsequent spatial tiles.

The computation-counter sequence is:

| Computation | `tile_idx` | `oc_group_idx` | `mac_index` |
|---|---:|---:|---|
| T0, G0 | 0 | 0 | 0–143 |
| T0, G1 | 0 | 1 | 0–143 |
| T0, G2 | 0 | 2 | 0–143 |
| ... | ... | ... | ... |
| T0, G7 | 0 | 7 | 0–143 |
| T1, G0 | 1 | 0 | 0–143 |
| ... | ... | ... | ... |
| T3, G7 | 3 | 7 | 0–143 |

There are $4\times8=32$ tile/group computations.

Each computation performs 144 MAC operations per PE.

The theoretical MAC operation count across the array is $32\times144\times16=73728$.

This excludes loading, requantization, writeback and control overhead.

At an ideal initiation interval of one MAC per cycle, each tile/group computation requires 144 MAC issue cycles. Actual total latency depends on pipeline latency, prefetch completion, requantization and writeback.

---

# 17. Design Decisions and Rationale

| Design decision | Reason |
|---|---|
| 16 PEs arranged 4 × 4 | Balance spatial and output-channel parallelism |
| One multiplier per PE | Simple and predictable parallel datapath |
| One INT32 accumulator per PE | Independent output accumulation |
| Lockstep MAC execution | Shared MAC index and simpler control |
| Activation-stationary scheduling | Avoid repeated activation loading |
| Four activation banks | One bank per spatial position |
| Four weight banks | One bank per output channel |
| Double buffering | Overlap data loading with computation |
| Independent buffer selectors | Activation and weight reuse have different schedules |
| Precomputed corrected bias | Avoid repeated zero-point subtraction in the MAC datapath |
| Per-PE requantization | Parallel output conversion |
| Parallel output writeback | Reduce writeback cycles |
| Tag-based weight-buffer management | Avoid unnecessary reloads when a requested group is already resident |
| No sliding-window reuse initially | Simpler implementation and verification |
| INT32 accumulation | Scalable arithmetic and compatibility with quantized inference |

---

# 18. Implementation and Verification Plan

The architecture will be implemented in stages.

## Stage 1: Arithmetic Units

Implement and verify:

- Signed INT8 × UINT8 multiplier.
- INT16 product handling.
- INT32 accumulator.
- Accumulator initialization using corrected bias.
- Requantization unit.
- Rounding-to-nearest, ties-to-even.
- UINT8 saturation and ReLU.

## Stage 2: Processing Element

Integrate:

- Multiplier.
- Accumulator.
- Requantization unit.
- Output register.

Verify the PE against Python-generated golden vectors.

## Stage 3: PE Array

Integrate all 16 PEs.

Verify:

- Activation broadcasting.
- Weight broadcasting.
- Lockstep MAC execution.
- Corrected-bias initialization.
- Parallel output generation.

## Stage 4: Buffers

Implement:

- Four activation banks per set.
- Four weight banks per set.
- Double buffering.
- Independent buffer selectors.
- Valid bits and weight-group tags.
- Loading and readiness handshakes.

## Stage 5: Address Generation and Controller

Implement:

- MAC counter.
- Output-channel group counter.
- Spatial tile row and column counters.
- Activation and weight load counters.
- FSM.
- Buffer switching.
- Prefetch coordination.
- Output address generation.

## Stage 6: Top-Level Verification

Compare complete hardware outputs against the Python reference.

Verify:

- Conv1.
- Conv2.
- Multiple spatial tiles.
- Multiple output-channel groups.
- Buffer switching.
- Loader stalls.
- Final tile and group handling.
- Invalid positions and channels.
- Correct output tensor ordering.

## Stage 7: Synthesis and Physical Design

Use:

- Icarus Verilog for simulation.
- GTKWave for waveform inspection.
- Yosys for synthesis.
- OpenSTA for timing analysis.
- OpenROAD for physical-design exploration.

Evaluate:

- Cell area.
- Timing.
- Critical paths.
- Buffer and memory implementation.
- Power estimates where supported.

---

# 19. Items Requiring RTL-Level Finalisation

The high-level architecture and scheduling policy are defined, but the following implementation details must be settled and verified during RTL development:

1. Exact activation and weight loader interfaces and memory bandwidth.
2. Exact physical mapping from output-bank local addresses to logical NHWC addresses.
3. Cycle-accurate buffer ownership and valid-bit update timing.
4. Weight-tag hit detection and inactive-buffer replacement timing.
5. Requantization and accumulator pipeline latency.
6. Exact `compute_done`, `requantize_done` and `writeback_done` timing.
7. Address-generation implementation and edge-mask behaviour.
8. Actual load, compute and writeback cycle counts.
9. Whether the available memory bandwidth permits complete prefetch overlap.

These are implementation-level specifications, not reasons to reopen the frozen PE organisation or scheduling strategy without evidence of a problem.

---

# 20. Final Architecture Summary

The initial accelerator consists of:

- A 4 × 4 array of 16 processing elements.
- Four spatial positions processed in parallel.
- Four output channels processed in parallel.
- UINT8 activations and INT8 weights.
- INT32 accumulation.
- Precomputed zero-point-corrected biases.
- Per-PE fixed-point requantization.
- Four activation banks and four weight banks per buffer set.
- Double-buffered activation and weight storage.
- Activation-stationary scheduling.
- Independent activation and weight buffer switching.
- One-group-ahead weight prefetch.
- Parallel 128-bit output writeback.
- A seven-state main controller.
- Independent activation and weight loaders.

The first implementation prioritizes correctness, understandable control, modular RTL and verification over aggressive data reuse or hardware optimization.

Once the baseline accelerator is working, further optimization can target memory bandwidth, sliding-window reuse, pipeline throughput, area and timing.