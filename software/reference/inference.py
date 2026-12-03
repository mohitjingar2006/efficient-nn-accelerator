"""Evaluate the trained CNN on the CIFAR-10 test set (floating-point reference)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "software" / "models"
sys.path.insert(0, str(MODELS_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "software" / "training"))
from cnn import BaselineCNN 
from prepare_data import MEAN, STD, get_dataloaders  

WEIGHTS_PATH = MODELS_DIR / "baseline_cnn.pth"
OUT_DIR = MODELS_DIR / "results"
NUM_SAMPLES = 16


@torch.no_grad()
def evaluate(model, loader, device):
    """Return test loss and accuracy (%)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, count = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / count, 100.0 * correct / count


@torch.no_grad()
def confusion_matrix(model, loader, device, num_classes):
    """Rows are true classes, columns are predicted classes."""
    model.eval()
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for images, labels in loader:
        preds = model(images.to(device)).argmax(1).cpu()
        pairs = labels * num_classes + preds
        matrix += torch.bincount(pairs, minlength=num_classes ** 2).reshape(
            num_classes, num_classes)
    return matrix.numpy()


def save_confusion_matrix(matrix, classes, out_dir):
    with open(out_dir / "confusion_matrix.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted", *classes])
        for name, row in zip(classes, matrix):
            writer.writerow([name, *row.tolist()])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: saved the confusion matrix as CSV only")
        return
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_samples(model, dataset, classes, device, out_dir):
    """Save sample images, their exact input tensors, logits and predictions."""
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(exist_ok=True)
    count = min(NUM_SAMPLES, len(dataset))
    images = torch.stack([dataset[i][0] for i in range(count)])
    labels = [int(dataset[i][1]) for i in range(count)]
    model.eval()
    logits = model(images.to(device)).cpu()
    probs = logits.softmax(1)

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    with open(sample_dir / "predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true", "predicted", "probability"])
        for i in range(count):
            pixels = ((images[i] * std + mean).clamp(0, 1) * 255).round().byte()
            name = f"sample_{i:02d}.png"
            Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(sample_dir / name)
            pred = int(probs[i].argmax())
            writer.writerow([name, classes[labels[i]], classes[pred],
                             f"{probs[i, pred].item():.4f}"])
    np.savez(sample_dir / "samples.npz", inputs=images.numpy(),
             logits=logits.numpy(), labels=np.array(labels))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, classes = get_dataloaders()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = BaselineCNN().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device,
                                     weights_only=True))
    model.eval()

    test_loss, test_acc = evaluate(model, test_loader, device)
    results = dict(test_accuracy=test_acc, test_loss=test_loss)
    (OUT_DIR / "test_results.json").write_text(json.dumps(results, indent=2))

    save_confusion_matrix(
        confusion_matrix(model, test_loader, device, len(classes)), classes, OUT_DIR)
    save_samples(model, test_loader.dataset, classes, device, OUT_DIR)

    print(f"Test loss {test_loss:.4f} | test accuracy {test_acc:.2f}%")
    print("Outputs:", OUT_DIR)


if __name__ == "__main__":
    main()