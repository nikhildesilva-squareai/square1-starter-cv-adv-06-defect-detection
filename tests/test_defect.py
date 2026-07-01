"""Starter tests for the defect detection pipeline."""

import tempfile
from pathlib import Path

import numpy as np
import pytest


def test_create_dataloaders(tmp_path):
    """create_dataloaders should return a dict with train/val/test keys."""
    from defect.data import create_dataloaders

    # Create minimal directory structure
    for split in ("train", "val", "test"):
        for cls in ("ok", "scratch", "dent"):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            # Create a tiny dummy image
            from PIL import Image
            img = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
            img.save(d / f"{cls}_0000.png")

    loaders = create_dataloaders(tmp_path, batch_size=2)
    assert isinstance(loaders, dict)
    assert set(loaders.keys()) >= {"train", "val", "test"}
    # Each loader should yield batches
    batch = next(iter(loaders["train"]))
    assert len(batch) == 2  # (images, labels)


def test_export_creates_file():
    """export_onnx should create an .onnx file on disk."""
    from defect.model import create_classifier
    from defect.deploy import export_onnx

    model = create_classifier(num_classes=3)
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "model.onnx"
        export_onnx(model, out_path)
        assert out_path.exists()
        assert out_path.stat().st_size > 0


def test_detect_drift_returns_score():
    """detect_drift should return a non-negative float score."""
    from defect.monitor import detect_drift

    rng = np.random.RandomState(0)
    ref = rng.randn(50, 128)
    # Shifted distribution — should produce a positive drift score
    new = rng.randn(50, 128) + 2.0

    score = detect_drift(ref, new)
    assert isinstance(score, float)
    assert score >= 0.0
