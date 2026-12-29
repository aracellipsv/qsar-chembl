import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.descriptors import compute_descriptors, morgan_fingerprints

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


def cross_validate(model, X, y, splitter):
    """Refit the model on each fold and return the per-fold scores."""
    folds = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[test_idx])
        folds.append({"fold": fold, **score(y[test_idx], y_pred)})
    return pd.DataFrame(folds)


def main():
    df = pd.read_csv("data/processed/egfr_pic50.csv")
    smiles = df["smiles"].tolist()
    y = df["pIC50"].to_numpy()

    feature_sets = {
        "descriptors": compute_descriptors(smiles).to_numpy(dtype=float),
        "Morgan 2048": morgan_fingerprints(smiles).astype(float),
    }

    splitter = KFold(n_splits=5, shuffle=True, random_state=0)
    rows = []
    for features, X in feature_sets.items():
        for name, model in build_models().items():
            scores = cross_validate(model, X, y, splitter)
            rows.append([features, name, scores["RMSE"].mean(), scores["RMSE"].std(ddof=1), scores["MAE"].mean(), scores["R2"].mean(), scores["R2"].std(ddof=1)])
            print(f"{features} - {name}: RMSE={scores['RMSE'].mean():.3f} (±{scores['RMSE'].std():.3f}), MAE={scores['MAE'].mean():.3f} (±{scores['MAE'].std():.3f}), R2={scores['R2'].mean():.3f} (±{scores['R2'].std():.3f})")
            pass

    results = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/metrics.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()