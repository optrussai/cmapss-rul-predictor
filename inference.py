"""Predict remaining useful life (RUL) for one engine from its sensor history.

Usage:
    python inference.py sample_engine.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

HERE = Path(__file__).parent
CFG = json.load(open(HERE / "config.json"))
BOOSTER = lgb.Booster(model_file=str(HERE / "model.txt"))
SENSORS, WIN, CAP = CFG["sensors"], CFG["window"], CFG["rul_cap"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("cycle").reset_index(drop=True)
    s = df[SENSORS]
    out = df[["cycle"] + SENSORS].copy()
    out[[f"{c}_mean" for c in SENSORS]] = s.rolling(WIN, min_periods=1).mean().values
    out[[f"{c}_std" for c in SENSORS]] = s.rolling(WIN, min_periods=2).std().fillna(0).values
    out[[f"{c}_slope5" for c in SENSORS]] = (s.diff(5).fillna(0) / 5).values
    return out[CFG["features"]]


def predict_rul(df: pd.DataFrame) -> float:
    """Return predicted cycles remaining, based on the latest cycle in df."""
    x = build_features(df).tail(1)
    return float(np.clip(BOOSTER.predict(x)[0], 0, CAP))


def predict_trajectory(df: pd.DataFrame) -> pd.DataFrame:
    """Return the RUL prediction at every cycle (useful for plotting)."""
    x = build_features(df)
    return pd.DataFrame({"cycle": x["cycle"].values,
                         "predicted_rul": np.clip(BOOSTER.predict(x), 0, CAP)})


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else HERE / "sample_engine.csv")
    print(f"Predicted remaining useful life: {predict_rul(data):.0f} cycles")
