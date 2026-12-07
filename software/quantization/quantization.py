"""Quantized-convolution inference, to measure the accuracy change.

Reads calibration_params.json (made by calibration.py), quantizes the weights
and biases of conv1 and conv2, runs the test set through integer arithmetic
that mirrors the accelerator, then dequantizes conv2's UINT8 output for the
fully connected layers, which stay in floating point. Compares the accuracy
with the floating-point model.

    python3 software/quantization/quantization.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "software" / "models"))
sys.path.insert(0, str(PROJECT_ROOT / "software" / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration import (DEFAULT_WEIGHTS, LAYERS, OUTPUT_PATH,  # noqa: E402
                         build_folded_model, file_sha256)
from prepare_data import get_dataloaders  # noqa: E402
import quant_utils as qu  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
INT32_MIN, INT32_MAX = -2 ** 31, 2 ** 31 - 1


def quantize_layers(folded, params):
    """INT8 weights and INT32 biases (plus M_int and n where the layer has them).

    Returns (layers, number of biases that had to saturate to INT32 per layer).
    """
    layers, bias_saturated = {}, {}
    for name, index, _, _ in LAYERS:
        info = params["layers"][name]
        weight = folded[index].weight.detach().double().numpy()
        bias = folded[index].bias.detach().double().numpy()
        w_scale = np.array(info["weight_scale"], dtype=np.float64)
        b_scale = np.array(info["bias_scale"], dtype=np.float64)
        w_scale = w_scale.reshape((-1,) + (1,) * (weight.ndim - 1))

        qw = np.clip(np.round(weight / w_scale), -qu.WEIGHT_MAX, qu.WEIGHT_MAX)
        qb = np.round(bias / b_scale)
        bias_saturated[name] = int(((qb > INT32_MAX) | (qb < INT32_MIN)).sum())
        qb = np.clip(qb, INT32_MIN, INT32_MAX)          # saturate if INT32 can't hold it
        layers[name] = {"qw": qw.astype(np.int8), "qb": qb.astype(np.int32)}
        if "m_int" in info:
            layers[name]["m_int"] = np.array(info["m_int"], dtype=np.int64)
            layers[name]["shift"] = np.array(info["shift"], dtype=np.int64)
    return layers, bias_saturated


# ---------------- Integer layers ----------------
# MACs run in float64, which is exact here: every product and partial sum is an
# integer far below 2**53, so the result equals true integer arithmetic.
def int_conv(q_in, zp_in, layer):
    """ACC = sum (qx - Zx) * qw + qb, 3x3, padding 1.

    Subtracting Zx first makes real 0 equal integer 0, so zero padding is exact.
    """
    x = torch.from_numpy(q_in - zp_in).double()
    w = torch.from_numpy(layer["qw"].astype(np.float64))
    acc = F.conv2d(x, w, padding=1).numpy().astype(np.int64)
    return acc + layer["qb"].astype(np.int64).reshape(1, -1, 1, 1)


def saturate_acc(acc, name, stats):
    """Saturate the accumulator to signed INT32, as a 32-bit accumulator would.

    Also records the largest magnitude seen before saturation. The worst-case
    sum for these layers (about 24 bits) is far below INT32, so this should
    never trigger; it makes the overflow behaviour explicit and counted.
    """
    s = stats[name]
    s["max_abs_acc"] = max(s["max_abs_acc"], int(np.abs(acc).max()))
    s["acc_saturated"] += int(((acc > INT32_MAX) | (acc < INT32_MIN)).sum())
    return np.clip(acc, INT32_MIN, INT32_MAX)


def max_pool(q):
    """2x2, stride 2, directly on UINT8 values (scale and zero-point unchanged)."""
    n, c, h, w = q.shape
    return q.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def integer_forward(images, layers, act, stats, folded):
    """Float image in, float logits out: integer convolutions, float FC layers."""
    zp = {name: a.get("zero_point") for name, a in act.items()}

    def requant(acc, name, out_name):
        layer = layers[name]
        shape = (1, -1) + (1,) * (acc.ndim - 2)
        q = qu.requantize(acc, layer["m_int"].reshape(shape),
                          layer["shift"].reshape(shape), zp[out_name])
        s = stats[name]
        s["saturated"] += int((q == qu.ACT_MAX).sum())
        s["count"] += q.size
        return q

    pixels = images.numpy().astype(np.float64)
    q = qu.quantize_activation(pixels, act["input"]["scale"], zp["input"])  # saturates to 0..255
    unclipped = np.round(pixels / act["input"]["scale"]) + zp["input"]
    stats["input"]["saturated"] += int(((unclipped < 0) | (unclipped > qu.ACT_MAX)).sum())
    stats["input"]["count"] += unclipped.size

    acc = saturate_acc(int_conv(q, zp["input"], layers["conv1"]), "conv1", stats)
    q = max_pool(requant(acc, "conv1", "conv1"))        # ReLU = clamp at Zy
    acc = saturate_acc(int_conv(q, zp["conv1"], layers["conv2"]), "conv2", stats)
    q = max_pool(requant(acc, "conv2", "conv2"))

    # Leave the integer domain, x = Sy * (q - Zy), then flatten + FC1 + ReLU + FC2
    x = act["conv2"]["scale"] * (q - zp["conv2"])
    return folded[6:](torch.from_numpy(x).float())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    params = json.loads(OUTPUT_PATH.read_text())
    if params["config"]["weights_sha256"] != file_sha256(args.weights):
        raise SystemExit("calibration_params.json was made from different weights. "
                         "Run calibration.py again.")

    _, folded = build_folded_model(args.weights)
    layers, bias_saturated = quantize_layers(folded, params)
    act = params["activations"]
    _, _, test_loader, _ = get_dataloaders()

    stats = {name: {"max_abs_acc": 0, "acc_saturated": 0, "saturated": 0, "count": 0}
             for name, _, _, _ in LAYERS}
    stats["input"] = {"saturated": 0, "count": 0}
    total = float_correct = int_correct = agree = 0
    with torch.no_grad():
        for images, labels in test_loader:
            labels = labels.numpy()
            pred_float = folded(images).argmax(1).numpy()
            pred_int = integer_forward(images, layers, act, stats,
                                       folded).argmax(1).numpy()
            total += len(labels)
            float_correct += int((pred_float == labels).sum())
            int_correct += int((pred_int == labels).sum())
            agree += int((pred_float == pred_int).sum())

    float_acc = 100.0 * float_correct / total
    int_acc = 100.0 * int_correct / total
    results = {
        "test_images": total,
        "float_test_accuracy": float_acc,
        "int8_test_accuracy": int_acc,
        "accuracy_drop": float_acc - int_acc,
        "prediction_agreement": 100.0 * agree / total,
        "input_percent_saturated":
            100.0 * stats["input"]["saturated"] / stats["input"]["count"],
        "layers": {name: {
            "max_abs_accumulator": s["max_abs_acc"],
            "accumulator_bits_needed": int(s["max_abs_acc"]).bit_length() + 1,
            "accumulator_values_saturated_to_int32": s["acc_saturated"],
            "bias_values_saturated_to_int32": bias_saturated[name],
            "percent_outputs_saturated_at_255":
                100.0 * s["saturated"] / s["count"],
        } for name, s in stats.items() if name != "input"},
    }
    (OUT_DIR / "quantization_results.json").write_text(json.dumps(results, indent=2))

    # Integer parameters for the RTL and for reference/test scripts
    arrays = {f"{name}_{key}": value
              for name, layer in layers.items() for key, value in layer.items()}
    arrays["input_scale"] = np.float64(act["input"]["scale"])
    arrays["input_zero_point"] = np.int64(act["input"]["zero_point"])
    for name in ("conv1", "conv2"):
        arrays[f"{name}_out_scale"] = np.float64(act[name]["scale"])
        arrays[f"{name}_out_zero_point"] = np.int64(act[name]["zero_point"])
    np.savez(OUT_DIR / "quantized_params.npz", **arrays)

    print(f"Float test accuracy           : {float_acc:.2f}%")
    print(f"Quantized-conv test accuracy  : {int_acc:.2f}%  "
          f"(drop {float_acc - int_acc:+.2f} points)")
    print(f"Same prediction as float on {100.0 * agree / total:.2f}% of images")
    for name, r in results["layers"].items():
        print(f"{name:6s} max |ACC| = {r['max_abs_accumulator']:>9d} "
              f"({r['accumulator_bits_needed']} bits) | saturation: "
              f"{r['percent_outputs_saturated_at_255']:.3f}% outputs at 255, "
              f"{r['accumulator_values_saturated_to_int32']} accumulators and "
              f"{r['bias_values_saturated_to_int32']} biases at the INT32 limit")
    print(f"input  {results['input_percent_saturated']:.4f}% of quantized pixels "
          f"clipped to 0..255")
    print("Saved to:", OUT_DIR)


if __name__ == "__main__":
    main()