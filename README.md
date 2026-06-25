# CIFAR-10: CNN From Scratch vs. Transfer Learning

A side-by-side comparison of two approaches to image classification on the CIFAR-10 dataset, built
in **PyTorch**. Both notebooks use the same data and the same training loop — the only difference is
the model — so the accuracy gap is a clean, controlled measurement of what a pretrained backbone
provides.

## Results

| Model | Approach | Test Accuracy |
|-------|----------|---------------|
| CNN from scratch | Trained from random initialization | **81.0%** |
| ResNet18 (transfer learning) | Pretrained on ImageNet, fine-tuned | **94.2%** |

Transfer learning improves test accuracy by **13 percentage points** on identical data.

## Notebooks

**`1_CIFAR10_FromScratch_PyTorch.ipynb`**
A three-block convolutional network trained from scratch, including:
- Data normalization and augmentation
- Train / validation / test split
- A grid search over learning rate, dropout, and dense-layer width (8 combinations)
- Full training of the best configuration

Best hyperparameters found: learning rate 0.001, dropout 0.3, 512 dense units.

**`2_CIFAR10_TransferLearning_PyTorch.ipynb`**
A ResNet18 pretrained on ImageNet, adapted to CIFAR-10 by replacing the final layer. Reaches higher
accuracy in only 5 epochs.

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) — 60,000 32×32 color images across 10
classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). It downloads
automatically via `torchvision` when the notebooks run.

## Methods

- **Framework:** PyTorch / torchvision
- **Regularization:** dropout, batch normalization, data augmentation (random horizontal flip)
- **Optimizer:** Adam with cross-entropy loss
- **Model selection:** grid search scored on a held-out validation set; the test set is used only
  for the final reported number
- **Transfer learning:** ResNet18 backbone pretrained on ImageNet, final layer replaced for 10
  classes, inputs resized to 224×224 with ImageNet normalization

## How to run

The notebooks are designed for Google Colab with a GPU runtime:

1. Open a notebook in [Google Colab](https://colab.research.google.com).
2. Select **Runtime → Change runtime type → GPU**.
3. Select **Runtime → Run all**.

They also run locally with a CUDA-capable GPU (see `requirements.txt`).

## Repository structure

```
.
├── 1_CIFAR10_FromScratch_PyTorch.ipynb     # baseline CNN + grid search
├── 2_CIFAR10_TransferLearning_PyTorch.ipynb # ResNet18 transfer learning
├── requirements.txt
└── README.md
```

## License

MIT
