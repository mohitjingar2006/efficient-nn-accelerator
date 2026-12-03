"""CIFAR-10 transforms and DataLoaders (official torchvision dataset)."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
BATCH_SIZE = 128
VAL_SIZE = 5000
NUM_WORKERS = 2
SEED = 42

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def get_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    # Same training images twice: with and without augmentation
    train_full = datasets.CIFAR10(DATA_DIR, train=True, transform=train_transform)
    val_full = datasets.CIFAR10(DATA_DIR, train=True, transform=eval_transform)
    test_set = datasets.CIFAR10(DATA_DIR, train=False, transform=eval_transform)

    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(train_full), generator=generator).tolist()
    val_set = Subset(val_full, indices[:VAL_SIZE])
    train_set = Subset(train_full, indices[VAL_SIZE:])

    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_set, shuffle=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)

    return train_loader, val_loader, test_loader, train_full.classes


if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    images, labels = next(iter(train_loader))
    print("Classes:", classes)
    print("Train / val / test images:", len(train_loader.dataset),
          len(val_loader.dataset), len(test_loader.dataset))
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)