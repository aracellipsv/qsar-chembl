"""Clean the raw ChEMBL download into one row per compound.

    python scripts/prepare_dataset.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.data import clean_activities


def main():
    raw = pd.read_csv("data/raw/chembl203_ic50_raw.csv")
    compounds, audit = clean_activities(raw)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    compounds.to_csv("data/processed/egfr_pic50.csv", index=False)
    audit.to_csv("results/cleaning_audit.csv", index=False)

    print(audit.to_string(index=False))
    print(f"\n{len(compounds)} compounds written to data/processed/egfr_pic50.csv")
    print(compounds["pIC50"].describe().to_string())

    replicates = compounds[compounds["n_measurements"] > 1]
    print(
        f"\n{len(replicates)} compounds have more than one measurement; "
        f"median within-compound SD = {replicates['pIC50_std'].median():.2f} log units"
    )


if __name__ == "__main__":
    main()

c = pd.read_csv("../data/processed/egfr_pic50.csv")
rep = c[c["n_measurements"] > 1]
print(len(rep), rep["pIC50_std"].median())