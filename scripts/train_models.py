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
from collections.abc import Sequence
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save files, never open a window
import matplotlib.pyplot as plt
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


def build_models() -> dict[str, object]:
    """The three estimators, rebuilt fresh so no fold reuses a fitted model.

    Returns:
        A mapping from model name to an unfitted scikit-learn estimator. The
        dummy is not filler: without a baseline there is no way to tell an
        R2 of 0.49 from a model that has learned nothing.
    """
    return {
        "Dummy (training median)": DummyRegressor(strategy="median"),
        "Ridge": make_pipeline(StandardScaler(with_mean=False),
                               RidgeCV(alphas=np.logspace(-2, 4, 25))),
        "Random forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features="sqrt",
            n_jobs=-1, random_state=0),
    }


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Score one fold.

    Args:
        y_true: Measured pIC50 values for the held-out compounds.
        y_pred: Predicted pIC50 values, same length and order.

    Returns:
        RMSE, MAE and R2. RMSE is in log units, so it can be read against
        the 0.30 replicate noise floor; R2 cannot.
    """
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def cross_validate(
    model,
    X: np.ndarray,
    y: np.ndarray,
    splitter,
    groups: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Refit the model on each fold and return the per-fold scores.

    Args:
        model: An unfitted estimator. It is refitted on every fold, so the
            same object can be reused across folds but not across schemes.
        X: Feature matrix of shape (n_compounds, n_features).
        y: Target vector of shape (n_compounds,).
        splitter: A scikit-learn splitter, KFold or GroupKFold.
        groups: Scaffold labels for GroupKFold, or None for KFold. KFold
            rejects a groups argument, which is why it is passed only when
            it is not None.

    Returns:
        One row per fold, with the fold index and its RMSE, MAE and R2. The
        spread across those rows matters as much as the mean: under the
        scaffold split it triples.
    """
    folds = []
    split = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for fold, (train_idx, test_idx) in enumerate(split):
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[test_idx])
        folds.append({"fold": fold, **score(y[test_idx], y_pred)})
    return pd.DataFrame(folds)


def main() -> None:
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

    # --- figures -------------------------------------------------------
    figures = Path("results/figures")
    figures.mkdir(parents=True, exist_ok=True)
    noise = df.loc[df["n_measurements"] > 1, "pIC50_std"].median()

    # 1. distribution of the target
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(y, bins=50, color="#2b6cb0")
    ax.set_xlabel("pIC50")
    ax.set_ylabel("Compounds")
    ax.set_title("EGFR pIC50 in ChEMBL after cleaning", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "pic50_distribution.png", dpi=150)
    plt.close(fig)

    # 2. the same models, scored two ways
    subset = results[results["model"] != "Dummy (training median)"]
    labels = (subset["features"] + " / " + subset["model"]).unique()
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, scheme, colour in [(-width / 2, "random 5-fold", "#2b6cb0"),
                                   (width / 2, "scaffold 5-fold", "#c05621")]:
        values = subset[subset["split"] == scheme]
        ax.bar(x + offset, values["RMSE"], width, yerr=values["RMSE_sd"],
               capsize=3, label=scheme, color=colour)
    ax.axhline(noise, ls="--", lw=1, color="#1a202c")
    ax.text(len(labels) - 0.5, noise + 0.02, "experimental noise", ha="right", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (pIC50 log units)")
    ax.set_title("The same models, scored two ways", fontsize=10)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "random_vs_scaffold.png", dpi=150)
    plt.close(fig)

    # 3. predictions on scaffolds the model never saw
    X = feature_sets["Morgan 2048"]
    train_idx, test_idx = next(GroupKFold(n_splits=5).split(X, y, groups))
    held_out = build_models()["Random forest"].fit(X[train_idx], y[train_idx]).predict(X[test_idx])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y[test_idx], held_out, s=8, alpha=0.3, edgecolor="none", color="#2b6cb0")
    lo, hi = 3.5, 11.5
    ax.plot([lo, hi], [lo, hi], color="#1a202c", lw=1)
    ax.fill_between([lo, hi], [lo - noise, hi - noise], [lo + noise, hi + noise],
                    color="#1a202c", alpha=0.08,
                    label=f"+/- {noise:.2f} log units (replicate noise)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Measured pIC50")
    ax.set_ylabel("Predicted pIC50")
    ax.set_title("Random forest on Morgan fingerprints, unseen scaffolds", fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "parity_scaffold_split.png", dpi=150)
    plt.close(fig)

    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
