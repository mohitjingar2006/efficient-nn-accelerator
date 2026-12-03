## Floating-point baseline
- Model: 2 conv (16, 32 filters, batch norm) + 2 FC (128, 10)
- Parameters: 268,746 trainable (268,650 after folding batch norm)
- MACs per image: 1,885,440
- Training: Adam, lr 0.001, batch size 128, 30 epochs, best epoch 26
- Validation accuracy: 76.02%
- Test accuracy: 74.95%