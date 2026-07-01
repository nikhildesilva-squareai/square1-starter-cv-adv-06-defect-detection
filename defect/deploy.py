"""ONNX export and edge inference for the defect classifier."""

from pathlib import Path

import numpy as np
import torch.nn as nn


def export_onnx(model: nn.Module, path: str | Path, input_size: tuple = (1, 3, 256, 256)):
    """Export a trained PyTorch model to ONNX format.

    Parameters
    ----------
    model : nn.Module
        Trained classifier.
    path : str or Path
        Destination path for the .onnx file.
    input_size : tuple
        Shape of the dummy input tensor (batch, channels, height, width).
    """
    raise NotImplementedError("TODO: export model to ONNX with torch.onnx.export")


def onnx_predict(model_path: str | Path, image: np.ndarray) -> tuple[str, float]:
    """Run inference on a single image using the ONNX model.

    Parameters
    ----------
    model_path : str or Path
        Path to the exported .onnx file.
    image : np.ndarray
        Preprocessed image array of shape (3, 256, 256) or (256, 256, 3).

    Returns
    -------
    tuple[str, float]
        Predicted class name and confidence score.
    """
    raise NotImplementedError("TODO: load ONNX model with onnxruntime and run inference")
