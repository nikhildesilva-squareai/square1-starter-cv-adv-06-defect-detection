"""Model creation and training for the defect classifier."""

import torch.nn as nn


def create_classifier(num_classes: int = 3) -> nn.Module:
    """Create a pretrained classifier adapted for defect detection.

    Parameters
    ----------
    num_classes : int
        Number of output classes.

    Returns
    -------
    nn.Module
        A fine-tunable classifier (e.g., ResNet-18 or MobileNetV2)
        with the final layer replaced for `num_classes` outputs.
    """
    raise NotImplementedError("TODO: load a pretrained backbone and replace the head")


def train(
    model: nn.Module,
    train_loader,
    val_loader,
    epochs: int = 10,
    lr: float = 1e-3,
):
    """Train the model and return the best checkpoint.

    Parameters
    ----------
    model : nn.Module
        The classifier to train.
    train_loader : DataLoader
        Training data.
    val_loader : DataLoader
        Validation data for early stopping / best-model selection.
    epochs : int
        Maximum number of training epochs.
    lr : float
        Learning rate.

    Returns
    -------
    nn.Module
        The model loaded with the best validation weights.
    """
    raise NotImplementedError("TODO: training loop with loss/accuracy tracking")
