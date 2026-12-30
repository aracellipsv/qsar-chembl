"""Turn raw ChEMBL activity records into a modelling table.

One row per compound. The target variable is pIC50.
"""

from typing import Optional

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_LARGEST = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()


def standardise_smiles(smiles: str) -> Optional[str]:
    """Strip salts and counter-ions, neutralise, canonicalise.

    Args:
        smiles: A SMILES string as published in ChEMBL, possibly a salt form.

    Returns:
        The canonical SMILES of the largest, neutralised fragment, or None
        when RDKit cannot parse the input. Callers must handle the None: a
        structure that does not parse has to be dropped, not silently kept.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = _LARGEST.choose(mol)
    mol = _UNCHARGER.uncharge(mol)
    return Chem.MolToSmiles(mol)


def clean_activities(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn one row per measurement into one row per compound.

    Args:
        raw: The ChEMBL download, one row per reported activity. Needs the
            columns canonical_smiles, pchembl_value and standard_relation.

    Returns:
        A pair (compounds, audit).

        compounds has one row per standardised structure, with columns
        smiles, pIC50 (the median of its measurements), pIC50_std (the
        spread between replicates, NaN when measured once) and
        n_measurements.

        audit has one row per cleaning step, with how many rows and how many
        compounds survived it. It is written to results/ so that the losses
        are visible rather than buried in the code.
    """
    steps = []

    def record(name, frame):
        steps.append({
            "step": name,
            "rows": len(frame),
            "compounds": frame["canonical_smiles"].nunique(),
        })

    df = raw.copy()
    record("raw activities", df)

    df = df[df["standard_relation"] == "="].copy()
    record("exact values only", df)

    df = df.dropna(subset=["canonical_smiles", "pchembl_value"])
    df["pIC50"] = df["pchembl_value"].astype(float)
    df["smiles_std"] = df["canonical_smiles"].map(standardise_smiles)
    df = df.dropna(subset=["smiles_std"])
    record("parsed by RDKit", df)

    spread = (
        df.groupby("smiles_std")["pIC50"]
        .agg(["median", "std", "count"])
        .rename(columns={"median": "pIC50", "std": "pIC50_std", "count": "n_measurements",
                         })
    )

    spread = spread[~(spread["pIC50_std"] > 1.0)]

    compounds = spread.reset_index().rename(columns={"smiles_std": "smiles"})
    steps.append({
        "step": "median per compound, replicate SD <= 1",
        "rows": len(compounds),
        "compounds": len(compounds),
    })

    return compounds, pd.DataFrame(steps)
