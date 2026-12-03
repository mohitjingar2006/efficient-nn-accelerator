"""Train the CNN; test-set evaluation lives in reference/inference.py."""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from prepare_data import BATCH_SIZE, MEAN, SEED, STD, get_dataloaders

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "software" / "models"
sys.path.insert(0, str(MODELS_DIR))
from cnn import BaselineCNN  # noqa: E402

LEARNING_RATE = 0.001
EPOCHS = 30


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over the data. Trains only if an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)

    return total_loss / count, 100.0 * correct / count


def save_conv_params(model, out_dir):
    """Conv weights (out, in, kH, kW) and biases, with batch norm folded in."""
    params = {}
    model.eval()
    f = model.features
    convs = [fuse_conv_bn_eval(f[0], f[1]), fuse_conv_bn_eval(f[4], f[5])]
    for number, conv in enumerate(convs, start=1):
        params[f"conv{number}_weight"] = conv.weight.detach().cpu().numpy()
        params[f"conv{number}_bias"] = conv.bias.detach().cpu().numpy()
    np.savez(out_dir / "conv_params.npz", **params)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: CUDA not available, training on CPU")

    train_loader, val_loader, _, _ = get_dataloaders()
    epochs = args.epochs
    out_dir = MODELS_DIR / "results"
    weights_path = MODELS_DIR / "baseline_cnn.pth"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = BaselineCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    (out_dir / "architecture.txt").write_text(
        f"{model}\n\nParameters: {sum(p.numel() for p in model.parameters())}\n")
    config = dict(dataset="CIFAR-10", batch_size=BATCH_SIZE, optimizer="Adam",
                  learning_rate=LEARNING_RATE, loss="CrossEntropyLoss",
                  epochs=epochs, seed=SEED, device=str(device),
                  mean=MEAN, std=STD,
                  augmentation=["RandomCrop(32, padding=4)", "RandomHorizontalFlip"],
                  torch_version=torch.__version__)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    history, best_val_acc, best_epoch = [], -1.0, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion,
                                          device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        seconds = time.time() - epoch_start
        history.append(dict(epoch=epoch, train_loss=train_loss,
                            train_acc=train_acc, val_loss=val_loss,
                            val_acc=val_acc, seconds=seconds))
        print(f"Epoch {epoch:2d}/{epochs} | train loss {train_loss:.4f} "
              f"acc {train_acc:.2f}% | val loss {val_loss:.4f} "
              f"acc {val_acc:.2f}% | {seconds:.1f}s")
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), weights_path)
    training_time = time.time() - start

    with open(out_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    results = dict(best_epoch=best_epoch, best_val_accuracy=best_val_acc,
                   training_time_seconds=training_time)
    (out_dir / "train_results.json").write_text(json.dumps(results, indent=2))

    # Export the convolution parameters of the best checkpoint
    model.load_state_dict(torch.load(weights_path, map_location=device,
                                     weights_only=True))
    save_conv_params(model, out_dir)

    print(f"\nBest epoch {best_epoch} | val accuracy {best_val_acc:.2f}% "
          f"| training time {training_time / 60:.1f} min")
    print("Weights:", weights_path)
    print("Next: python3 software/reference/inference.py")


if __name__ == "__main__":
    main()