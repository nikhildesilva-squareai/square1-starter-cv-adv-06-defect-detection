"""Drift detection and production monitoring."""

import numpy as np
import torch.nn as nn


def extract_embeddings(model: nn.Module, loader) -> np.ndarray:
    """Extract feature embeddings from a DataLoader using the model backbone.

    Parameters
    ----------
    model : nn.Module
        Trained classifier — embeddings are taken from the penultimate layer.
    loader : DataLoader
        Images to embed.

    Returns
    -------
    np.ndarray
        Array of shape (N, D) where N is number of images and D is
        the embedding dimension.
    """
    raise NotImplementedError("TODO: forward pass through backbone, collect embeddings")


def detect_drift(ref_embeddings: np.ndarray, new_embeddings: np.ndarray) -> float:
    """Compute a drift score between reference and new embeddings.

    Parameters
    ----------
    ref_embeddings : np.ndarray
        Embeddings from the reference set (e.g., validation split).
    new_embeddings : np.ndarray
        Embeddings from a window of production images.

    Returns
    -------
    float
        A scalar drift score. Higher values indicate greater distribution
        shift. Choose a metric such as MMD, cosine distance between
        PCA-projected centroids, or a KS statistic on a scalar projection.
    """
    raise NotImplementedError("TODO: compute drift score between embedding distributions")
