"""Baseline CIFAR-10 CNN, kept simple so it maps cleanly onto the accelerator."""
import torch
from torch import nn


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 3x32x32 -> 16x16x16
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),   # 0
            nn.BatchNorm2d(16),                                     # 1
            nn.ReLU(),                                              # 2
            nn.MaxPool2d(kernel_size=2, stride=2),                  # 3
            # Block 2: 16x16x16 -> 32x8x8
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),  # 4
            nn.BatchNorm2d(32),                                     # 5
            nn.ReLU(),                                              # 6
            nn.MaxPool2d(kernel_size=2, stride=2),                  # 7
        )

        self.classifier = nn.Sequential(
            # 32x8x8 -> 2048 -> 128 -> 10
            nn.Flatten(),                     # 0
            nn.Linear(32 * 8 * 8, 128),       # 1
            nn.ReLU(),                        # 2
            nn.Linear(128, num_classes),      # 3
        )

    def forward(self, x):
        """Return raw scores (logits), as nn.CrossEntropyLoss expects."""
        return self.classifier(self.features(x))

    @torch.no_grad()
    def predict_proba(self, x):
        """Softmax probabilities, for inference only."""
        was_training = self.training
        self.eval()
        probs = torch.softmax(self(x), dim=1)
        self.train(was_training)
        return probs


if __name__ == "__main__":
    model = BaselineCNN()
    print(model)

    x = torch.randn(1, 3, 32, 32)
    for layer in [*model.features, *model.classifier]:
        x = layer(x)
        print(f"{type(layer).__name__:10s} {tuple(x.shape[1:])}")

    total = sum(p.numel() for p in model.parameters())
    print("Trainable parameters:", total)  # expected: 268746