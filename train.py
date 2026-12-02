"""Train an RUL (remaining useful life) model on NASA C-MAPSS FD001."""
import json, numpy as np, pandas as pd, lightgbm as lgb, joblib
from pathlib import Path

D = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "model"; OUT.mkdir(exist_ok=True)
COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
WIN, CAP = 30, 125


def load(name):
    return pd.read_csv(D / f"{name}.txt", sep=r"\s+", header=None, names=COLS)


def features(df):
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")[SENSORS]
    roll_mean = g.rolling(WIN, min_periods=1).mean().reset_index(level=0, drop=True)
    roll_std = g.rolling(WIN, min_periods=2).std().reset_index(level=0, drop=True).fillna(0)
    slope = g.diff(5).fillna(0) / 5
    out = df[["unit", "cycle"] + SENSORS].copy()
    out[[f"{c}_mean" for c in SENSORS]] = roll_mean.values
    out[[f"{c}_std" for c in SENSORS]] = roll_std.values
    out[[f"{c}_slope5" for c in SENSORS]] = slope.values
    return out


train = load("train_FD001")
train["rul"] = (train.groupby("unit")["cycle"].transform("max") - train["cycle"]).clip(upper=CAP)
Xtr = features(train)
FEATS = [c for c in Xtr.columns if c != "unit"]
ytr = train.sort_values(["unit", "cycle"])["rul"].values

model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                          min_child_samples=40, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, verbose=-1)
model.fit(Xtr[FEATS], ytr)

test = load("test_FD001")
Xte = features(test).groupby("unit").tail(1)
y_true = pd.read_csv(D / "RUL_FD001.txt", header=None)[0].clip(upper=CAP).values
y_pred = np.clip(model.predict(Xte[FEATS]), 0, CAP)

err = y_pred - y_true
rmse = float(np.sqrt(np.mean(err ** 2)))
mae = float(np.mean(np.abs(err)))
nasa = float(np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1)))
metrics = {"dataset": "C-MAPSS FD001", "test_engines": 100, "rmse": round(rmse, 2),
           "mae": round(mae, 2), "nasa_score": round(nasa, 1), "rul_cap": CAP, "window": WIN}
print(json.dumps(metrics, indent=2))

joblib.dump(model, OUT / "model.joblib")
json.dump({"features": FEATS, "sensors": SENSORS, "window": WIN, "rul_cap": CAP},
          open(OUT / "config.json", "w"), indent=2)
json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
