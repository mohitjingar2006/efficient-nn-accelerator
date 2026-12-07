# CNN Floating-Point Baseline

Reference model for the CNN inference accelerator project. All later work (quantization, hardware mapping, accuracy-vs-area trade-offs) should be compared against the numbers in this document.

## 1. Final Baseline (Floating Point)

| Item | Value |
|---|---|
| Architecture | 2 conv layers (16, 32 filters, batch norm) + 2 FC layers (128, 10) |
| Trainable parameters | 268,746 |
| Parameters after folding batch norm | 268,650 |
| MACs per image | 1,885,440 |
| Optimizer | Adam, lr = 0.001 |
| Batch size | 128 |
| Epochs | 30 (best epoch: 26) |
| Validation accuracy | 76.02% |
| Test accuracy | 74.95% |
| Total training time | about 333 s (about 11 s per epoch after epoch 1) |

Notes:
- The 96-parameter difference after folding equals the batch-norm scale and shift terms for 48 channels (16 + 32 channels x 2 parameters). Folding BN into the conv weights and biases removes these at inference time, so the accelerator does not need a separate BN stage.
- The ~1.07 point gap between validation (76.02%) and test (74.95%) accuracy is small. Note that the reported weights come from epoch 26, chosen by best validation accuracy, so the validation number is slightly optimistic; the test number is the one to compare against.

## 2. Experiment History

Three changes were made in sequence. Each one was a deliberate decision.

### Run 1: Plain CNN, no batch norm, 20 epochs

The first run trained the CNN directly with no extra regularization or normalization.

| Metric | Value |
|---|---|
| Test accuracy | 73.28% |
| Test loss | 0.7839 |
| Best epoch | 20 |
| Best validation accuracy | 72.84% |
| Training time | 257.8 s |

### Run 2: Add batch normalization

Batch normalization was added for faster convergence. Dropout was deliberately **not** added, because no overfitting was observed (validation accuracy tracked or exceeded training accuracy for almost the entire run, see Appendix A).

### Run 3: Extend training to 30 epochs

Validation accuracy was still improving at epoch 20, with some dips, so training was extended to 30 epochs. The best epoch was 26 (val 76.02%).

### Summary of changes

| Run | Change | Epochs | Best val acc | Test acc |
|---|---|---|---|---|
| 1 | Baseline CNN, no BN | 20 | 72.84% | 73.28% |
| 2 + 3 | + Batch norm, 30 epochs | 30 | 76.02% | 74.95% |

Net improvement: +3.18 points on validation and +1.67 points on test accuracy.

Note: runs 2 and 3 are reported only as a combined result (BN + 30 epochs). The isolated effect of BN alone at 20 epochs is not recorded here. Re-running BN at 20 epochs would separate the two effects if that is needed later.

## 3. Training Observations

The full per-epoch log is in Appendix A. Key points:

- **No overfitting:** Validation accuracy is above training accuracy for epochs 1-29. Only at epoch 30 does training accuracy (74.48%) slightly exceed validation accuracy (74.30%). This supports skipping dropout. (Training metrics are averaged over the epoch, while validation is evaluated at the end of it.)
- **Noisy validation curve:** Dips appear at epochs 10-11, 15, 17, 19 and again at 29-30, but the trend is upward.
- **Peak at epoch 26:** Validation accuracy 76.02% and validation loss 0.7060 (the lowest in the run). Epochs 27-28 are close (75.76% and 75.82%), so the model is plateauing around 75-76% validation accuracy.
- **Diminishing returns:** From epoch 21 onward, validation accuracy stays within a 74-76% band while training accuracy keeps creeping up (72.4% to 74.5%). More epochs at this learning rate are unlikely to help much; a learning-rate schedule or more capacity would be the next levers.
- **Final epoch is not the best:** The epoch-30 weights (val 74.30%) are worse than epoch 26, so the checkpoint should be taken from epoch 26.

## 4. Relevance to the Accelerator

- **Compute budget:** 1,885,440 MACs per image is the workload the accelerator must sustain per inference.
- **Weight storage:** 268,650 weights after BN folding (about 262 KiB at 8 bits per weight, about 1 MiB at FP32). This sets on-chip memory requirements.
- **BN folding:** Deploy the folded model so the hardware only implements conv/FC with bias plus activation.
- **Reference accuracy:** Any quantized or approximate hardware implementation should be judged against **74.95% test accuracy**.

## 5. Next Steps (suggested)

- [ ] Export folded weights from the epoch-26 checkpoint and verify folded-model accuracy matches 74.95%
- [ ] Post-training quantization (INT8, then lower bit widths) and measure accuracy drop
- [ ] Per-layer MAC and memory breakdown for dataflow and PE array sizing
- [ ] Bit-accurate software model to compare against RTL output

## Appendix A: Complete Training Log (Batch Norm, 30 Epochs)

Best epoch in bold. Values rounded for display (losses to 4 decimals, accuracies to 2).

| Epoch | Train loss | Train acc (%) | Val loss | Val acc (%) | Time (s) |
|---|---|---|---|---|---|
| 1 | 1.5300 | 44.03 | 1.2167 | 56.96 | 14.29 |
| 2 | 1.2575 | 54.41 | 1.0645 | 62.46 | 11.47 |
| 3 | 1.1515 | 58.87 | 1.0648 | 63.40 | 11.38 |
| 4 | 1.0903 | 61.14 | 0.9699 | 66.04 | 11.18 |
| 5 | 1.0472 | 62.72 | 1.0322 | 64.84 | 11.21 |
| 6 | 1.0146 | 63.90 | 0.9042 | 68.58 | 11.13 |
| 7 | 0.9830 | 64.97 | 0.8773 | 69.34 | 10.99 |
| 8 | 0.9521 | 66.43 | 0.8550 | 70.54 | 11.50 |
| 9 | 0.9273 | 67.33 | 0.8536 | 70.52 | 11.57 |
| 10 | 0.9123 | 67.80 | 0.8588 | 69.72 | 10.69 |
| 11 | 0.8906 | 68.31 | 0.8701 | 69.76 | 10.64 |
| 12 | 0.8711 | 69.39 | 0.8169 | 71.86 | 10.76 |
| 13 | 0.8622 | 69.60 | 0.8013 | 72.44 | 10.93 |
| 14 | 0.8564 | 69.89 | 0.7941 | 73.08 | 11.69 |
| 15 | 0.8422 | 70.59 | 0.8247 | 71.54 | 10.80 |
| 16 | 0.8224 | 71.18 | 0.8021 | 72.66 | 10.57 |
| 17 | 0.8184 | 70.87 | 0.8459 | 71.34 | 10.47 |
| 18 | 0.8047 | 71.56 | 0.7487 | 74.20 | 10.87 |
| 19 | 0.7993 | 71.75 | 0.7972 | 72.86 | 10.95 |
| 20 | 0.7889 | 72.34 | 0.7549 | 73.66 | 10.67 |
| 21 | 0.7854 | 72.45 | 0.7593 | 74.30 | 10.90 |
| 22 | 0.7737 | 72.97 | 0.7353 | 74.46 | 11.35 |
| 23 | 0.7682 | 73.20 | 0.7581 | 74.52 | 11.00 |
| 24 | 0.7699 | 72.79 | 0.7462 | 74.92 | 10.63 |
| 25 | 0.7555 | 73.48 | 0.7466 | 74.74 | 10.89 |
| **26** | **0.7496** | **73.52** | **0.7060** | **76.02** | **10.25** |
| 27 | 0.7497 | 73.55 | 0.7098 | 75.76 | 10.68 |
| 28 | 0.7447 | 73.93 | 0.7072 | 75.82 | 11.42 |
| 29 | 0.7268 | 74.39 | 0.7242 | 75.40 | 11.02 |
| 30 | 0.7303 | 74.48 | 0.7469 | 74.30 | 11.02 |