"""Data loading and augmentation for the defect detection pipeline."""

from pathlib import Path

import pandas as pd


def create_dataloaders(data_dir: str | Path, batch_size: int = 32):
    """Create train, val, and test DataLoaders with appropriate augmentations.

    Parameters
    ----------
    data_dir : str or Path
        Root dataset directory containing train/, val/, test/ subfolders.
    batch_size : int
        Batch size for all loaders.

    Returns
    -------
    dict[str, DataLoader]
        Keys: "train", "val", "test".
    """
    raise NotImplementedError("TODO: build DataLoaders with torchvision transforms")


def load_production_stream(csv_path: str | Path) -> pd.DataFrame:
    """Load the production_stream.csv file.

    Parameters
    ----------
    csv_path : str or Path
        Path to production_stream.csv.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: timestamp, image_file, class,
        production_line, shift.
    """
    raise NotImplementedError("TODO: load and parse the production stream CSV")
