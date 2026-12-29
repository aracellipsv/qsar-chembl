"""Turn raw ChEMBL activity records into a modelling table.

One row per compound. The target variable is pIC50.
"""

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")  

_LARGEST = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()


def standardise_smiles(smiles):
    """Strip salts and counter-ions, neutralise, canonicalise.

    Returns None when RDKit cannot parse the molecule.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = _LARGEST.choose(mol)
    mol = _UNCHARGER.uncharge(mol)
    return Chem.MolToSmiles(mol)


def clean_activities(raw):
    """Clean the raw table and return (compounds, audit)."""
    steps = []   

    def record(name, frame):
        steps.append({
            "step": name, 
            "rows": len(frame),
            "compounds": frame["canonical_smiles"].nunique(),       
        })

    df = raw.copy()
    record("raw activities", df)

    df = df[df["standard_relation"] == "="]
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