"""pipeline.py — End-to-end defect detection pipeline.

Run this script to execute the full capstone workflow:
  1. Load and explore the dataset
  2. Train the defect classifier
  3. Evaluate on the test set
  4. Export to ONNX
  5. Simulate production inference
  6. Detect and visualise data drift
"""

from pathlib import Path


DATA_DIR = Path("dataset")
MODEL_PATH = Path("model.onnx")


def main():
    """Run the full pipeline."""
    # TODO: Step 1 — EDA
    # TODO: Step 2 — Create DataLoaders
    # TODO: Step 3 — Train model
    # TODO: Step 4 — Evaluate on test set
    # TODO: Step 5 — Export to ONNX and test inference
    # TODO: Step 6 — Drift detection on production stream
    print("Pipeline complete.")


if __name__ == "__main__":
    main()
