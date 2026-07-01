# End-to-End CV System: Defect Detection for Manufacturing — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Computer Vision Advanced · Project 6.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) and is the **same standardized dataset every learner uses** — so results are comparable. It is 100% synthetic and Square 1-owned (no third-party or personal data). You can also download it as a single file from the project page on Square 1.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Defect Detection for Manufacturing — Capstone Project

End-to-end computer vision system: train a defect classifier, export to ONNX for edge deployment, and monitor for data drift in production.

## Quick Start

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the dataset (run from project root)
python generate_dataset.py

# 4. Run the full pipeline
python pipeline.py

# 5. Run tests
pytest tests/
```

## Project Structure

```
defect/
  __init__.py
  data.py        # Data loading and augmentation
  model.py       # Model creation and training
  deploy.py      # ONNX export and inference
  monitor.py     # Drift detection and monitoring
pipeline.py      # End-to-end entry point
tests/
  test_defect.py # Starter tests
```

## TODO

- [ ] Implement data loading with augmentation (`defect/data.py`)
- [ ] Fine-tune a pretrained classifier (`defect/model.py`)
- [ ] Export to ONNX and run CPU inference (`defect/deploy.py`)
- [ ] Build drift detection pipeline (`defect/monitor.py`)
- [ ] Wire everything together in `pipeline.py`
- [ ] Write up results in this README
