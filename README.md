# C-MAPSS RUL Predictor

**Open-source remaining useful life (RUL) model for predictive maintenance, by [Optruss](https://optruss.com).**

A lightweight LightGBM model that estimates how many operating cycles a turbofan engine has left before failure, using its sensor history. It's trained on NASA's public C-MAPSS benchmark (FD001).

[![Hugging Face model](https://img.shields.io/badge/🤗%20Model-Optruss%2Fcmapss--rul--predictor-yellow)](https://huggingface.co/Optruss/cmapss-rul-predictor)
[![Live demo](https://img.shields.io/badge/Live%20demo-Try%20it-blue)](https://huggingface.co/spaces/Optruss/rul-predictor)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

## Results (FD001 test set, 100 engines)

| Metric | Value |
|---|---|
| RMSE | **15.46 cycles** |
| MAE | 11.39 cycles |
| NASA score | 361.7 |

## Quick start

The trained model is hosted on Hugging Face:

```bash
pip install -r requirements.txt
```

```python
from huggingface_hub import snapshot_download
import sys, pandas as pd

path = snapshot_download("Optruss/cmapss-rul-predictor")
sys.path.insert(0, path)
from inference import predict_rul

df = pd.read_csv(f"{path}/sample_engine.csv")
print(f"{predict_rul(df):.0f} cycles remaining")
```

Or try it in your browser, with nothing to install: **[huggingface.co/spaces/Optruss/rul-predictor](https://huggingface.co/spaces/Optruss/rul-predictor)**

## Train it yourself

1. Download the C-MAPSS files (`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`) into `data/`.
2. Run `python train.py`.

This writes `model/model.joblib`, `model/config.json` and `model/metrics.json`. Training takes under a minute on a laptop CPU.

## How it works

- **Inputs:** 14 degradation-sensitive sensors (`s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`).
- **Features:** current values, plus a 30-cycle rolling mean, a rolling standard deviation and a 5-cycle slope for each sensor (57 features).
- **Model:** LightGBM regressor with 600 trees. RUL targets are capped at 125 cycles.

## Limitations

This is a benchmark baseline trained on simulated data with one operating condition and one fault mode. Real equipment needs retraining on its own telemetry. It contains no customer data.

## Data citation

A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," PHM 2008. NASA Prognostics Center of Excellence.

## About Optruss

Optruss is an AI-native asset intelligence platform built in Riyadh. It combines CMMS, a digital twin, preventive maintenance and predictive AI for mining, energy, logistics and manufacturing. **Free forever for 1 site and 5 users** at [optruss.com](https://optruss.com).
