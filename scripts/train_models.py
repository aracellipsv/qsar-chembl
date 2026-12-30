"""Train and evaluate the QSAR models.

    python scripts/train_models.py

Two things this script is built around:

1. Every model is compared against a DummyRegressor that always predicts the
   training median. A model that cannot beat it has learned nothing, and R2
   on its own will not tell you that.
2. Every model is evaluated twice: with a random split and with a split by
   Bemis-Murcko scaffold. The gap between the two is the honest estimate of
   what happens on a new chemical series.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.descriptors import compute_descriptors, morgan_fingerprints
from src.splits import scaffold_groups


def build_models():
    return {
        "Dummy (training median)": DummyRegressor(strategy="median"),
        "Ridge": make_pipeline(StandardScaler(with_mean=False),
                               RidgeCV(alphas=np.logspace(-2, 4, 25))),
        "Random forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features="sqrt",
            n_jobs=-1, random_state=0),
    }


def score(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def cross_validate(model, X, y, splitter, groups=None):
    """Refit the model on each fold and return the per-fold scores."""
    folds = []
    split = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for fold, (train_idx, test_idx) in enumerate(split):
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[test_idx])
        folds.append({"fold": fold, **score(y[test_idx], y_pred)})
    return pd.DataFrame(folds)


def main():
    df = pd.read_csv("data/processed/egfr_pic50.csv")
    smiles = df["smiles"].tolist()
    y = df["pIC50"].to_numpy()

    groups = scaffold_groups(smiles)
    print(f"{len(df)} compounds, {len(set(groups))} distinct Murcko scaffolds")

    feature_sets = {
        "descriptors": compute_descriptors(smiles).to_numpy(dtype=float),
        "Morgan 2048": morgan_fingerprints(smiles).astype(float),
    }
    schemes = {
        "random 5-fold": (KFold(n_splits=5, shuffle=True, random_state=0), None),
        "scaffold 5-fold": (GroupKFold(n_splits=5), groups),
    }

    rows = []
    for scheme, (splitter, group_arg) in schemes.items():
        for features, X in feature_sets.items():
            for name, model in build_models().items():
                scores = cross_validate(model, X, y, splitter, group_arg)
                rows.append({
                    "features": features,
                    "split": scheme,
                    "model": name,
                    "RMSE": scores["RMSE"].mean(),
                    "RMSE_sd": scores["RMSE"].std(ddof=1),
                    "MAE": scores["MAE"].mean(),
                    "R2": scores["R2"].mean(),
                    "R2_sd": scores["R2"].std(ddof=1),
                })
                print(f"{scheme:16s} | {features:12s} | {name:24s} "
                      f"RMSE {rows[-1]['RMSE']:.3f}  R2 {rows[-1]['R2']:.3f}", flush=True)

    results = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/metrics.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
