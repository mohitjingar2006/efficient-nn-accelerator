"""Calibrate the convolution layers of the trained CNN for UINT8/INT8 quantization.

Only conv1 and conv2 are quantized; the fully connected layers stay in floating
point.

Runs calibration images through the trained model (batch norm folded into the
convolutions), keeps the running min/max of every activation tensor, and
writes scales, zero-points and requantization multipliers (M_int, n) to
calibration_params.json.

    python3 software/quantization/calibration.py
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "software" / "models"
sys.path.insert(0, str(MODELS_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "software" / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnn import BaselineCNN  # noqa: E402
from prepare_data import DATA_DIR, SEED, VAL_SIZE, eval_transform  # noqa: E402
import quant_utils as qu  # noqa: E402

DEFAULT_WEIGHTS = MODELS_DIR / "baseline_float_7495.pth"
OUTPUT_PATH = Path(__file__).resolve().parent / "calibration_params.json"
NUM_IMAGES = 1000
BATCH_SIZE = 64

# (layer, index in the folded model, input tensor, output tensor).
# Weight scales are per output channel. Max-pool keeps the scale and zero-point
# of the tensor before it. The quantized part ends after pool2: conv2's UINT8
# output is dequantized for the floating-point FC layers.
LAYERS = [
    ("conv1", 0, "input", "conv1"),
    ("conv2", 3, "conv1", "conv2"),
]
# Where activations are observed: index in the folded model -> tensor name.
# Observed after ReLU, so the minimum is 0 and Z_y = 0.
OBSERVE = {1: "conv1", 4: "conv2"}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_folded_model(weights_path):
    """Load the trained model and fold batch norm into the two convolutions.

    Returns (original model, folded nn.Sequential). The folded model is what
    the accelerator computes in floating point.
    """
    model = BaselineCNN()
    model.load_state_dict(torch.load(weights_path, map_location="cpu",
                                     weights_only=True))
    model.eval()
    f, c = model.features, model.classifier
    folded = nn.Sequential(
        fuse_conv_bn_eval(f[0], f[1]),   # 0  conv1 (batch norm folded)
        nn.ReLU(),                       # 1
        nn.MaxPool2d(2),                 # 2
        fuse_conv_bn_eval(f[4], f[5]),   # 3  conv2 (batch norm folded)
        nn.ReLU(),                       # 4
        nn.MaxPool2d(2),                 # 5
        nn.Flatten(),                    # 6
        c[1],                            # 7  fc1
        nn.ReLU(),                       # 8
        c[3],                            # 9  fc2
    )
    return model, folded.eval()


def get_calibration_loader(num_images, batch_size):
    """First num_images of the 45,000 training images (no augmentation).

    Uses the same seeded permutation as prepare_data.get_dataloaders(), so the
    images never overlap the 5,000 validation images.
    """
    full = datasets.CIFAR10(DATA_DIR, train=True, transform=eval_transform)
    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(full), generator=generator).tolist()
    subset = Subset(full, indices[VAL_SIZE:][:num_images])
    return DataLoader(subset, batch_size=batch_size, shuffle=False)


class RangeTracker:
    """running_min = min(running_min, current_min), same for the maximum."""

    def __init__(self):
        self.min = float("inf")
        self.max = float("-inf")

    def update(self, tensor):
        self.min = min(self.min, tensor.min().item())
        self.max = max(self.max, tensor.max().item())


@torch.no_grad()
def collect_ranges(model, folded, loader):
    trackers = {name: RangeTracker() for name in ["input", *OBSERVE.values()]}
    checked = False
    for images, _ in loader:
        if not checked:   # folding must not change the model's outputs
            diff = (model(images) - folded(images)).abs().max().item()
            print(f"Batch norm folding check: max |logit difference| = {diff:.2e}")
            assert diff < 1e-3, "folded model differs from the trained model"
            checked = True
        trackers["input"].update(images)
        x = images
        for index, layer in enumerate(folded):
            x = layer(x)
            if index in OBSERVE:
                trackers[OBSERVE[index]].update(x)
    return trackers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--num-images", type=int, default=NUM_IMAGES)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    model, folded = build_folded_model(args.weights)
    loader = get_calibration_loader(args.num_images, args.batch_size)
    trackers = collect_ranges(model, folded, loader)

    # Activation scale and zero-point from the observed ranges
    activations = {}
    for name, tracker in trackers.items():
        scale, zero_point = qu.activation_qparams(tracker.min, tracker.max)
        activations[name] = {"min": tracker.min, "max": tracker.max,
                             "scale": scale, "zero_point": zero_point}

    # Weight scales and requantization multipliers, layer by layer
    layers = {}
    for name, index, in_name, out_name in LAYERS:
        weight = folded[index].weight.detach().double().numpy()
        w_scale = qu.symmetric_weight_scales(weight, per_channel=True)
        s_x = activations[in_name]["scale"]
        multiplier = s_x * w_scale / activations[out_name]["scale"]
        pairs = [qu.multiplier_to_fixed_point(float(m)) for m in multiplier]
        layers[name] = {
            "input": in_name,
            "output": out_name,
            "weight_granularity": "per_channel",
            "weight_scale": w_scale.tolist(),
            "bias_scale": (s_x * w_scale).tolist(),    # Sb = Sx * Sw, Zb = 0
            "multiplier": multiplier.tolist(),
            "m_int": [p[0] for p in pairs],
            "shift": [p[1] for p in pairs],
        }

    params = {
        "config": {
            "num_calibration_images": len(loader.dataset),
            "batch_size": args.batch_size,
            "seed": SEED,
            "weights_file": args.weights.name,
            "weights_sha256": file_sha256(args.weights),
            "activation_format": "UINT8, asymmetric, per tensor",
            "weight_format": "INT8, symmetric, per output channel",
            "quantized_layers": "conv1, conv2 (FC layers stay floating point)",
            "bias_format": "INT32, scale = Sx*Sw, zero-point 0",
            "m_int_bits": qu.MINT_BITS,
        },
        "activations": activations,
        "layers": layers,
    }
    OUTPUT_PATH.write_text(json.dumps(params, indent=2))

    print(f"\nCalibrated on {len(loader.dataset)} training images")
    print(f"{'tensor':12s} {'min':>9s} {'max':>9s} {'scale':>10s} {'zero-point':>10s}")
    for name, a in activations.items():
        print(f"{name:12s} {a['min']:9.4f} {a['max']:9.4f} "
              f"{a.get('scale', float('nan')):10.6f} {a.get('zero_point', '-'):>10}")
    print()
    for name, entry in layers.items():
        if "shift" in entry:
            error = max(abs(mi / 2 ** n / m - 1) for mi, n, m in
                        zip(entry["m_int"], entry["shift"], entry["multiplier"]))
            print(f"{name:6s} shift n = {min(entry['shift'])}..{max(entry['shift'])}, "
                  f"max relative error of M_int/2^n = {error:.1e}")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()