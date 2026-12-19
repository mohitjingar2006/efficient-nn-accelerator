# Quantization Specification
## INT8 Quantization, Calibration, Batch-Norm Folding, Requantization and Quantized Accuracy

**Status:** Baseline results recorded — convolution layers only  
**Model:** `software/models/baseline_float_7495.pth` (floating point, 74.95% CIFAR-10 test accuracy)  
**Last updated:** 2026-12-15

---

# Summary

| Item | Value |
|---|---|
| Quantized layers | Conv1 and Conv2, each with ReLU and max-pool |
| Floating-point layers | FC1 and FC2 (float32, in software) |
| Activations | UINT8, asymmetric, per tensor |
| Weights | INT8, symmetric, per output channel |
| Biases | INT32, scale $S_xS_w$, zero point 0 |
| Accumulator | INT32 (largest observed magnitude 163,506, which needs 19 bits) |
| Requantization | Per-channel $M_{int}/2^n$, round to nearest even, add $Z_y$, clamp |
| Float test accuracy | 74.95% |
| Quantized-convolution test accuracy | 74.65% |
| Accuracy drop | 0.30 percentage points (30 of 10,000 images) |
| Predictions identical to float | 98.71% of test images |

---

# Scope: What Is and Is Not Quantized

**Conv1 and Conv2 are quantized. The fully connected layers (FC1, FC2) remain floating point.**

| Stage | Executes in | Number format |
|---|---|---|
| Input image (normalized) | Software, before the accelerator | float32 → UINT8 |
| Conv1, ReLU, max-pool | Accelerator | INT8 weights, UINT8 activations, INT32 accumulator |
| Conv2, ReLU, max-pool | Accelerator | INT8 weights, UINT8 activations, INT32 accumulator |
| Dequantization of the Conv2 output | Software | UINT8 → float32 |
| Flatten, FC1, ReLU, FC2 | Software | float32 |

```text
image (float32, normalized)
   |  quantize (software):  q = clip(round(x / 0.016141) + 123, 0, 255)
   v
Conv1 -> requantize + ReLU -> UINT8 -> max-pool        scale 0.040938, zero point 0
   v
Conv2 -> requantize + ReLU -> UINT8 -> max-pool        scale 0.039532, zero point 0
   |  dequantize (software):  x = 0.039532 * q
   v
flatten -> FC1 -> ReLU -> FC2   (float32)  ->  logits  ->  argmax
```

The accelerator scope is the convolution layers (architecture specification, section 1). The fully connected layers hold 98.1% of the parameters (263,562 of 268,650) but only 14.0% of the multiply-accumulate operations (263,424 of 1,885,440). The two convolutions therefore carry 86.0% of the arithmetic, which is where integer hardware pays off first.

Every accuracy figure in this document is for this hybrid model: quantized convolutions followed by floating-point fully connected layers.

---

# 1. Why INT8 Quantization

| Reason | Detail for this design |
|---|---|
| Smaller storage | The 5,040 convolution weights (432 in Conv1, 4,608 in Conv2) take 5,040 bytes as INT8 against 20,160 bytes as float32. The 48 biases take 192 bytes as INT32. The 2,304-byte buffer budget in the architecture specification is sized for 8-bit values. |
| Simple datapath | Each PE needs an 8-bit × 8-bit multiplier and an integer adder, not floating-point units. |
| Exact accumulation | Products accumulate in INT32 with no rounding, so the only errors come from the deliberate quantization steps. |
| Bit-exact verification | The whole datapath is integer, so the RTL can be compared with the Python reference value for value, not within a tolerance. |
| Small accuracy cost | Post-training quantization of the convolutions costs 0.30 percentage points (section 9), with no retraining. |
| Standard scheme | UINT8 activations, INT8 weights and an INT32 accumulator are the common convention for integer inference. |

Post-training quantization was chosen over quantization-aware training because the measured accuracy loss is already small, and it keeps the flow simple: train once in floating point, then calibrate.

Narrower formats (for example INT4) and floating-point formats (for example FP16) were not evaluated.

---

# 2. Batch Normalization Folding

At inference, batch normalization is a fixed per-channel affine function. It is folded into the preceding convolution, so the hardware has no batch-norm stage.

For output channel $c$ with batch-norm parameters $\gamma_c,\beta_c$, running mean $\mu_c$, running variance $\sigma_c^2$ and $\epsilon=10^{-5}$ (the PyTorch default):

$$
s_c=\frac{\gamma_c}{\sqrt{\sigma_c^2+\epsilon}}
$$

$$
W'_c=s_c\,W_c,\qquad b'_c=(b_c-\mu_c)\,s_c+\beta_c
$$

The layer order Conv → BatchNorm → ReLU becomes Conv′ → ReLU. The model is in evaluation mode, so the running statistics are used.

- Implementation: `torch.nn.utils.fusion.fuse_conv_bn_eval`, called from `build_folded_model()` in `software/quantization/calibration.py`.
- Folding happens **before** calibration and weight quantization. All scales are computed from the folded weights $W'$ and biases $b'$.
- The parameter count falls from 268,746 (with batch-norm scale and shift) to 268,650.
- Check: the folded and original models differ by at most 3.81e-6 in any logit on the first calibration batch. `calibration.py` asserts this difference is below 1e-3.

Quantizing first and folding afterwards would be wrong, because the folded weights would no longer be on the INT8 grid.

---

# 3. Activation Quantization: UINT8, Asymmetric, Per Tensor

For a tensor with observed range $[x_{min},x_{max}]$:

$$
S_x=\frac{x_{max}-x_{min}}{255},\qquad Z_x=\operatorname{round}\left(\frac{-x_{min}}{S_x}\right)
$$

$$
q=\operatorname{clip}\left(\operatorname{round}\left(\frac{x}{S_x}\right)+Z_x,\;0,\;255\right),\qquad \hat{x}=S_x\,(q-Z_x)
$$

- **Scales are floating-point numbers and are never rounded.** Only the zero point $Z_x$ and the quantized values $q$ are integers.
- **Real zero is always representable.** The range is widened to include 0 ($x_{min}\leftarrow\min(x_{min},0)$, $x_{max}\leftarrow\max(x_{max},0)$), so $x=0$ maps exactly to $q=Z_x$. This matters for ReLU and for zero padding.
- **Per tensor** means one $(S_x,Z_x)$ pair for the whole tensor. One zero point per layer input keeps the PE datapath simple, because the same $Z_x$ is applied to every tap of every output.
- Rounding is round half to even (NumPy `round`).

## 3.1 Calibrated parameters

| Tensor | Observed at | $x_{min}$ | $x_{max}$ | Scale $S$ | Zero point $Z$ |
|---|---|---:|---:|---:|---:|
| Input | Normalized image | −1.9895 | 2.1265 | 0.016141 | 123 |
| Conv1 output | After ReLU | 0 | 10.4391 | 0.040938 | 0 |
| Conv2 output | After ReLU | 0 | 10.0807 | 0.039532 | 0 |

Max-pool does not change these parameters. A pooled value is one of the values already in the window, and rounding is monotonic, so pooling the quantized values gives the same result as quantizing the pooled values.

The two outputs are observed **after ReLU**. Their minimum is therefore 0 and their zero point is 0, so the lower clamp at 0 in the requantizer performs the ReLU (section 7).

## 3.2 The input range

The input is normalized with the CIFAR-10 mean and standard deviation used in `prepare_data.py`. The range of a normalized pixel is $[-\mu/\sigma,\,(1-\mu)/\sigma]$ for each colour channel:

| Channel | Minimum | Maximum |
|---|---:|---:|
| R | −1.9895 | 2.0591 |
| G | −1.9803 | 2.1265 |
| B | −1.7068 | 2.1158 |

The calibrated input range, −1.9895 to 2.1265, is exactly the combined mathematical range (minimum from R, maximum from G). No valid image can fall outside it, so input values are never clipped.

The three colour channels share one scale. The rounding error of the input is at most $S_x/2=0.00807$ in normalized units, which is between 0.50 and 0.54 of one original 8-bit pixel level, depending on the channel.

---

# 4. Weight Quantization: INT8, Symmetric, Per Output Channel

Applied to the batch-norm-folded weights $W'$:

$$
S_{w,c}=\frac{\max\left|W'_c\right|}{127},\qquad
q_w=\operatorname{clip}\left(\operatorname{round}\left(\frac{W'_c}{S_{w,c}}\right),\,-127,\,127\right)
$$

- **Symmetric:** the zero point is 0, so a real weight of 0 is the integer 0 and the MAC needs no weight zero-point term.
- **Range −127 to 127:** this keeps the grid symmetric. The hardware multiplier still accepts −128 (architecture specification, section 9.2).
- **Per output channel:** each filter has its own scale, 16 scales for Conv1 and 32 for Conv2. Folding multiplies each filter by its own $\gamma_c/\sqrt{\sigma_c^2+\epsilon}$, so filter magnitudes can differ, and a single per-tensor scale would be set by the largest filter and leave the others with fewer effective levels.
- **Cost:** one $(M_{int},n)$ pair per output channel (section 7), shared by the four spatial PEs that process that channel.
- **Layout:** each output channel is flattened in the order $k=(c\times3+r)\times3+s$ for input channel $c$, kernel row $r$ and kernel column $s$. This is the row-major flattening of PyTorch's `[out, in, kH, kW]` weights and matches the architecture specification, section 5.

The fully connected weights are not quantized.

---

# 5. Bias Representation: INT32

The accumulator holds $\sum(q_x-Z_x)\,q_w$, whose real-valued scale is $S_x S_{w,c}$. The bias must be on the same scale to be added directly:

$$
S_{b,c}=S_x\,S_{w,c},\qquad Z_b=0,\qquad q_{b,c}=\operatorname{round}\left(\frac{b'_c}{S_{b,c}}\right)
$$

The result is saturated to the INT32 range if it does not fit.

**Why INT32.** One accumulator step is $1/M$ times smaller than one activation step, where $M=S_xS_w/S_y$ is the requantization multiplier of section 7. From the calibrated shifts this ratio is about 128 to 2,048 for Conv1 and 256 to 1,024 for Conv2, so a bias expressed on the accumulator scale needs far more than 8 bits. The rounding error of the bias is at most $S_b/2$, which is below one accumulator step.

## 5.1 Corrected bias

The accelerator does not subtract $Z_x$ inside the MAC loop. Expanding the sum:

$$
ACC=q_b+\sum_{k=0}^{K-1}(q_{x,k}-Z_x)\,q_{w,k}
=\underbrace{\left(q_b-Z_x\sum_{k=0}^{K-1}q_{w,k}\right)}_{C}+\sum_{k=0}^{K-1}q_{x,k}\,q_{w,k}
$$

The corrected bias $C$ is computed offline for each output channel, over all $K$ taps ($K=27$ for Conv1 and $K=144$ for Conv2), and loaded as the initial accumulator value.

| Layer | Input zero point $Z_x$ | Corrected bias |
|---|---:|---|
| Conv1 | 123 | $C=q_b-123\sum q_w$ (the size of the correction depends on each channel's weight sum) |
| Conv2 | 0 | $C=q_b$ |

**Padding requirement.** With the corrected bias, every tap contributes $(q_x-Z_x)\,q_w$, including taps on the zero padding. Padded positions must therefore hold the integer $Z_x$ (123 for Conv1, 0 for Conv2), not 0. The software model in `quantization.py` subtracts $Z_x$ before the convolution, where zero padding is the same thing.

## 5.2 Accumulator range

| Layer | Largest observed magnitude | Bits needed (signed) | Worst-case sum of $q_xq_w$ |
|---|---:|---:|---:|
| Conv1 | 163,506 | 19 | 27 × 255 × 127 = 874,395 |
| Conv2 | 152,846 | 19 | 144 × 255 × 127 = 4,663,440 |

With a weight of −128 the worst cases are -881,280 and -4,700,160. Even the larger value is about 457 times below the INT32 limit of 2,147,483,647, and the corrected bias does not change that conclusion.

**Overflow policy.** The architecture requires that the accumulator never overflows silently.
- `mac_reference.py` raises `AccumulatorOverflowError` if the INT32 range is exceeded.
- `quantization.py` saturates the accumulator to INT32 and counts the events (`accumulator_values_saturated_to_int32` in `quantization_results.json`).

The two behave identically whenever no overflow occurs, which cannot happen for these layers by the bounds above.

---

# 6. Calibration Dataset and Procedure

Calibration measures the range of every activation tensor, using forward passes through the trained floating-point model. No training or weight update takes place.

| Setting | Value |
|---|---|
| Model | The batch-norm-folded floating-point model |
| Images | The first 1,000 of the 45,000 training images, in the order of the seeded split used by `prepare_data.py` (seed 42) |
| Excluded data | The 5,000 validation images and the 10,000 test images are never used |
| Preprocessing | Evaluation transform only (normalization), with no augmentation |
| Batch size | 64 (16 batches, the last with 40 images) |

**Procedure.** For every observed tensor, keep a running minimum and maximum over all batches:

$$
x_{min}\leftarrow\min(x_{min},\ \text{batch min}),\qquad
x_{max}\leftarrow\max(x_{max},\ \text{batch max})
$$

| Observation point | Tensor |
|---|---|
| Model input | `input` |
| After Conv1 and ReLU | `conv1` |
| After Conv2 and ReLU | `conv2` |

From these ranges `calibration.py` computes the scales and zero points (section 3), the weight and bias scales (sections 4 and 5), and the requantization multipliers (section 7). The fully connected layers are not observed.

**Output:** `software/quantization/calibration_params.json`

| Key | Contents |
|---|---|
| `config` | Image count, batch size, seed, weights file name and its SHA-256 hash |
| `activations` | For each tensor: `min`, `max`, `scale`, `zero_point` |
| `layers` | For `conv1` and `conv2`: `weight_scale`, `bias_scale`, `multiplier`, `m_int`, `shift`, one entry per output channel |

`quantization.py` compares the stored hash with the weights file it loads and stops if they differ, so stale parameters cannot be used by mistake.

**Why min/max.** It is simple and deterministic, and it cannot clip any value seen during calibration. Its weakness is sensitivity to outliers: the Conv1 and Conv2 maxima (10.44 and 10.08) set the top level, so every value shares the resulting step of about 0.04. In practice this has not cost much: 0.000% of outputs reached 255 on the test set, and the accuracy drop is 0.30 points. Percentile or error-minimizing calibration was not needed and was not tried. The sensitivity of the ranges to the number of calibration images was not studied.

---

# 7. Fixed-Point Requantization

After accumulation, each output must be returned to UINT8 on the next tensor's scale. Writing the accumulator in real terms gives $ACC\cdot S_xS_{w,c}$, so:

$$
Q_y=\operatorname{round}\left(ACC\cdot\frac{S_xS_{w,c}}{S_y}\right)+Z_y
$$

$$
M_c=\frac{S_xS_{w,c}}{S_y}\approx\frac{M_{int,c}}{2^{n_c}}
$$

The real multiplier $M_c$ is a floating-point number, so it is approximated by an unsigned 32-bit integer and a right shift.

## 7.1 Choosing $M_{int}$ and $n$

Write $M=m\cdot2^{e}$ with $0.5\le m<1$. Then:

$$
M_{int}=\operatorname{round}(m\cdot2^{32}),\qquad n=32-e
$$

If $M_{int}$ rounds up to $2^{32}$, it is halved and $n$ is reduced by one. The result is always **normalized**, $2^{31}\le M_{int}<2^{32}$, and the relative error of the approximation is at most $2^{-32}\approx2.3\times10^{-10}$. The shift must lie in 1 to 62 (a 6-bit field); calibration stops with an error otherwise.

| Layer | Shift $n$ | Multiplier range implied by $n$ | Largest relative error of $M_{int}/2^n$ |
|---|---|---|---:|
| Conv1 | 39 to 42 | 0.00049 to 0.0078 | 1.3e-10 |
| Conv2 | 40 to 41 | 0.00098 to 0.0039 | 2.0e-10 |

Each output channel has its own pair. The four spatial PEs working on one channel share it.

## 7.2 Arithmetic and widths

| Quantity | Format |
|---|---|
| $ACC$ | Signed INT32 |
| $M_{int}$ | Unsigned UINT32, **zero-extended** (never sign-extended) |
| $ACC\times M_{int}$ | Signed INT64 (the magnitude is below $2^{31}\cdot2^{32}=2^{63}$) |
| $n$ | 6-bit unsigned, range 1 to 62 |
| $Z_y$ | UINT8 |
| Output | UINT8 |

## 7.3 Operation order (frozen)

$$
\begin{aligned}
T &= \operatorname{RNE}\left(\frac{ACC\times M_{int}}{2^{n}}\right)\\
Q_y &= T+Z_y\\
Q_{out} &= \operatorname{clip}(Q_y,\ Z_y,\ 255)
\end{aligned}
$$

The zero point is added **after** rounding, and the order must not change. The lower clamp is $Z_y$, because $Z_y$ is the integer that represents real 0, so clamping there is the ReLU. For both convolutions $Z_y=0$, so this is the same as clamping at 0.

## 7.4 Worked example

The weight scale below is **illustrative**, not a real channel. Take $S_x=0.016141$ (Conv1 input), $S_y=0.040938$ (Conv1 output), $S_w=0.004$, $Z_y=0$:

$$
M=\frac{0.016141\times0.004}{0.040938}=0.0015771166\quad\Rightarrow\quad M_{int}=3{,}468{,}116{,}114,\ n=41
$$

$M_{int}/2^{41}=0.0015771166154$, a relative error of 2.4e-11.

| $ACC$ | Real result $ACC\times M$ | Rounded $T$ | $Q_y$ |
|---:|---:|---:|---:|
| 5,000 | 7.8856 | 8 | 8 |
| −3,000 | −4.7313 | −5 | 0 (clamped: the ReLU) |

---

# 8. Round to Nearest, Ties to Even

**Rule.** Round to the nearest integer. When the value is exactly halfway between two integers, choose the neighbour that is even.

Round-half-up always moves ties in the same direction, which adds a small systematic bias. Round-half-to-even sends half of the ties down and half up, so the average error is zero.

**Integer implementation.** Let $x=ACC\times M_{int}$ (signed 64-bit) and shift right by $n$:

```text
floor     = x >> n                    arithmetic shift, rounds toward minus infinity
remainder = x - (floor << n)          the n bits that were shifted out, 0 <= remainder < 2^n
half      = 1 << (n - 1)
round_up  = (remainder > half) or (remainder == half and floor is odd)
result    = floor + round_up
```

This is correct for negative values too, because $x=\text{floor}+\text{remainder}/2^n$ always holds with a non-negative remainder.

**Examples** ($M=0.5$, so exact ties occur at every odd accumulator value):

| $ACC$ | $ACC\times0.5$ | Result |
|---:|---:|---:|
| 1 | 0.5 | 0 |
| 3 | 1.5 | 2 |
| 5 | 2.5 | 2 |
| 7 | 3.5 | 4 |
| −1 | −0.5 | 0 |
| −3 | −1.5 | −2 |
| −5 | −2.5 | −2 |
| −7 | −3.5 | −4 |

An exact tie needs the discarded bits to be exactly `1000…0`, which is uncommon with real multipliers. The RTL must still implement it for bit-exact agreement.

**Verification.**
- `quant_utils.rounding_right_shift()` implements the rule above, and `pe_reference.py` uses the same function.
- `test_pe_reference.py` compares it with exact rational arithmetic (Python `Fraction`, which also rounds half to even) on 30,000 random cases with random shifts from 1 to 62, and on a grid of INT32 boundary values.
- A further test checks that the PE reference and `quant_utils.requantize()` (used by `quantization.py`) give identical results.

---

# 9. Quantized Inference Accuracy

All results use the official CIFAR-10 test set of 10,000 images. The test set was not used for calibration, and the model checkpoint was chosen on the validation set (best epoch 26, validation accuracy 76.02%).

| Configuration | Test accuracy |
|---|---:|
| Floating point (batch-norm folded, all layers float) | 74.95% |
| Quantized Conv1 and Conv2, float FC1 and FC2 | 74.65% |
| **Change** | **−0.30 points** (30 images) |

| Measure | Result |
|---|---|
| Images with the same predicted class as float | 98.71% (129 of 10,000 images changed prediction) |
| Conv1 outputs saturated at 255 | 0.000% |
| Conv2 outputs saturated at 255 | 0.000% |
| Largest accumulator magnitude | 163,506 (Conv1), 152,846 (Conv2) |

**Reading the result.**
- Only 129 predictions changed, so the 30-image difference comes entirely from those: 30 more images went from correct to wrong than from wrong to correct.
- Comparing the same images is less noisy than comparing two independent accuracy figures, which each carry a standard error of about 0.4 points on 10,000 images.
- Saturation is effectively zero, so the min/max calibration ranges clip almost nothing.

These numbers were recorded with `quantization.py` on the 10,000-image test set and can be regenerated with the commands in section 12.

---

# 10. Quantization Error Analysis

## 10.1 Error sources

| Source | Where | Bound | Value for this network |
|---|---|---|---|
| Batch-norm folding | Weights and biases | Exact in real arithmetic | Largest logit difference 3.81e-6 (floating-point rounding only) |
| Input rounding | Image quantization | $\lvert\Delta x\rvert\le S_x/2$ | 0.00807 in normalized units (0.50 to 0.54 of an original pixel level) |
| Weight rounding | Each INT8 weight | $\lvert\Delta W\rvert\le S_{w,c}/2=\max\lvert W'_c\rvert/254$ | At most 0.39% of the channel's largest weight |
| Bias rounding | INT32 bias | $\lvert\Delta b\rvert\le S_b/2$ | Below one accumulator step |
| Accumulation | INT32 sum | Exact | 0 |
| Multiplier approximation | $M_{int}/2^n$ | Relative error $\le2^{-32}$ | 1.3e-10 (Conv1), 2.0e-10 (Conv2) |
| Output rounding | Each requantized value | $\lvert\Delta y\rvert\le S_y/2$ | 0.0205 (Conv1), 0.0198 (Conv2), in real units |
| Clipping | Values above $x_{max}$ | Saturate at 255 | 0.000% of outputs on the test set |
| ReLU and max-pool | Integer operations | Exact | 0 |
| Dequantization before FC1 | $x=S\,(q-Z)$ | Exact apart from float32 rounding | About 0 |

The largest rounding errors come from the 8-bit grids themselves: input rounding, weight rounding and output rounding. Folding, accumulation, the multiplier approximation, ReLU and pooling add essentially nothing.

## 10.2 How the errors combine

Rounding errors are small and approximately independent, so they add in quadrature. To first order, one real-valued Conv output (before output rounding) has error variance:

$$
\sigma^2\approx\frac{S_x^2}{12}\sum_{k=0}^{K-1}w_k^2+\frac{S_{w}^2}{12}\sum_{k=0}^{K-1}x_k^2
$$

where $w_k$ are the real weights, $x_k$ the real inputs, and $S_w$ is the scale of that output channel. Output rounding then adds $S_y^2/12$. Each layer's output error becomes part of the next layer's input, and the Conv2 error propagates into the floating-point layers, which add no quantization error of their own.

An error changes the final class only when the two largest logits are close. This is why a network can show small per-element errors and still flip only 1.29% of predictions.

## 10.3 Measured effect

- The test accuracy changes by 0.30 points, and 98.71% of predictions are unchanged (section 9).
- Clipping is negligible (0.000% saturated outputs), so the error is dominated by rounding, not by range limits.
- Accumulator and multiplier errors are far below the rounding errors above.

## 10.4 Risks to watch

| Risk | Effect | Mitigation |
|---|---|---|
| A rare large activation sets $x_{max}$ | Coarser step for every value | Percentile or error-minimizing calibration |
| Calibration images not representative | Clipping on real inputs | More or more varied calibration images |
| A multiplier outside the supported shift range | Calibration stops | Check $S_x$, $S_w$ and $S_y$; this has not happened |
| Different weights than at calibration | Wrong scales | The SHA-256 check stops `quantization.py` |

## 10.5 Not yet measured

- Per-layer error inside the network (for example signal-to-noise ratio of the Conv1 and Conv2 outputs), and which source dominates in each layer.
- Per-class accuracy and the quantized confusion matrix.
- Sensitivity to the number of calibration images.
- The effect of per-tensor instead of per-channel weight scales.
- Percentile calibration.
- Quantizing FC1 and FC2. FC1 alone holds 262,272 parameters (about 256 KiB as INT8, 1 MiB as float32), so it is the largest remaining memory saving.

---

# 11. Requirements for the RTL

| Item | Requirement |
|---|---|
| Activation and weight formats | UINT8 activations, INT8 weights (the multiplier accepts −128 to 127) |
| Initial accumulator value | The corrected bias $C=q_b-Z_x\sum q_w$, one per output channel |
| Padding value | The integer $Z_x$ of the layer input: 123 for Conv1, 0 for Conv2 |
| Multiplier $M_{int}$ | Unsigned 32-bit, zero-extended; $ACC\times M_{int}$ is a signed 64-bit product |
| Shift $n$ | 6-bit field, range 1 to 62, per output channel |
| Rounding | Round to nearest, ties to even, after the right shift |
| Zero point | $Z_y$ added after rounding |
| ReLU and saturation | Clamp to the range $[Z_y,\ 255]$ |
| Max-pool | On UINT8 values, with no rescaling |
| Accumulator overflow | Must not occur silently (it cannot occur for Conv1 and Conv2) |
| Weight order | $k=(c\times3+r)\times3+s$ for every output channel |

---

# 12. Reproducing the Results

Run from the project root:

```bash
python3 software/quantization/calibration.py       # writes calibration_params.json
python3 software/quantization/quantization.py      # integer inference, accuracy, saves parameters
python3 verification/tests/test_mac_reference.py   # MAC reference tests
python3 verification/tests/test_pe_reference.py    # PE reference tests
```

| File | Role |
|---|---|
| `software/quantization/calibration.py` | Folds batch norm, collects ranges, writes scales, zero points, $M_{int}$ and $n$ |
| `software/quantization/quantization.py` | Quantizes weights and biases, runs integer inference on the test set |
| `software/quantization/quant_utils.py` | Shared arithmetic: scales, zero points, fixed-point multiplier, round-half-even shift, requantization |
| `software/quantization/calibration_params.json` | Calibration output |
| `software/quantization/quantization_results.json` | Accuracy, accumulator sizes, saturation counts |
| `software/quantization/quantized_params.npz` | INT8 weights, INT32 biases, $M_{int}$, $n$, scales and zero points for Conv1 and Conv2 |
| `software/reference/mac_reference.py` | Bit-accurate MAC model |
| `software/reference/pe_reference.py` | Bit-accurate processing-element model (MAC, requantization, zero point, ReLU, saturation) |

`quantization.py` and `calibration.py` use the weights file set by `DEFAULT_WEIGHTS` in `calibration.py`. After retraining, rerun calibration before quantization.