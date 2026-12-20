"""Inference only. The JSON booster and feature map come from the locked pipeline."""
import hashlib
import json
from pathlib import Path
import numpy as np
import xgboost as xgb

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "preprocessing.json").read_text(encoding="utf-8"))
THRESHOLD = SPEC["threshold"]
NAMES = ["Age", "Sex", "Histological type", "Tumor size", "Tumor extension",
         "Multifocality", "AJCC M category"]
LEVELS = {1: ["Female", "Male"], 2: ["PTC", "FTC", "OCA"],
          4: ["Intrathyroidal / localized", "Capsular invasion only", "Extrathyroidal extension"],
          5: ["No", "Yes"], 6: ["M0", "M1", "MX"]}
EXAMPLE = [65, 0, 0, 2.0, 0, 0, 0]

def load_model():
    data = (HERE / "xgboost_model.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != SPEC["model_sha256"]:
        raise ValueError("Model integrity check failed")
    model = xgb.Booster()
    model.load_model(bytearray(data))
    model.set_param({"nthread": 1, "device": "cpu"})
    if model.num_features() != 15 or model.num_boosted_rounds() != 220:
        raise ValueError("Incompatible model")
    return model

def encode(rows):
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] != 7 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Enter seven valid predictors.")
    if not ((a[:,0] >= 60) & (a[:,0] <= 90) & (a[:,0] % 1 == 0)).all():
        raise ValueError("Age must be an integer from 60 to 90.")
    if not ((a[:,3] >= 0.1) & (a[:,3] <= 50.1)).all():
        raise ValueError("Tumor size must be between 0.1 and 50.1 cm.")
    cols = []
    for key, levels in SPEC["categories"].items():
        v = a[:,int(key)]
        if not np.isin(v, levels).all():
            raise ValueError("Unknown category for " + NAMES[int(key)])
        cols.extend(v == level for level in levels)
    return np.column_stack(cols + [a[:,0],a[:,3]]).astype(np.float32)

def predict(model, rows):
    matrix = xgb.DMatrix(encode(rows), nthread=1)
    p = model.predict(matrix)
    # XGBoost exact, tree-path-dependent SHAP contributions on the raw margin.
    raw = model.predict(matrix, pred_contribs=True, approx_contribs=False)
    owners = np.asarray(SPEC["owners"])
    phi = np.column_stack([raw[:,:-1][:,owners==i].sum(axis=1) for i in range(7)])
    base = raw[:,-1]
    reconstructed = 1 / (1 + np.exp(-(base.astype(float) + phi.sum(axis=1,dtype=float))))
    if not np.allclose(reconstructed, p, rtol=0, atol=2e-6):
        raise ArithmeticError("SHAP additivity check failed")
    return p, base, phi

def describe(row):
    return [LEVELS[i][int(v)] if i in LEVELS else
            (f"{v:g} years" if i == 0 else f"{v:g} cm") for i,v in enumerate(row)]

