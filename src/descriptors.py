from collections.abc import Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator

DESCRIPTOR_FUNCTIONS = {
    "MolWt": Descriptors.MolWt,
    "LogP": Crippen.MolLogP,
    "TPSA": rdMolDescriptors.CalcTPSA,
    "NumHDonors": Lipinski.NumHDonors,
    "NumHAcceptors": Lipinski.NumHAcceptors,
    "NumRotatableBonds": Lipinski.NumRotatableBonds,
    "RingCount": Lipinski.RingCount,
    "NumAromaticRings": Lipinski.NumAromaticRings,
    "FractionCSP3": Lipinski.FractionCSP3,
    "HeavyAtomCount": Lipinski.HeavyAtomCount,
}

def compute_descriptors(smiles: Sequence[str]) -> pd.DataFrame:
    """Physicochemical descriptors, one row per molecule.

    Ten global properties: size, lipophilicity, polarity, flexibility and
    the rest of what a medicinal chemist reads off a structure at a glance.
    Few enough to interpret, and that is the point of having them next to
    the fingerprints.

    Args:
        smiles: Standardised SMILES strings. Every one must parse; run them
            through src.data.standardise_smiles first.

    Returns:
        A DataFrame of shape (len(smiles), 10) indexed by the input SMILES,
        one column per entry of DESCRIPTOR_FUNCTIONS.
    """
    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        rows.append({name: func(mol) for name, func in DESCRIPTOR_FUNCTIONS.items()})
    return pd.DataFrame(rows, index = smiles)

def morgan_fingerprints(
    smiles: Sequence[str], radius: int = 2, n_bits: int = 2048
) -> np.ndarray:
    """Binary Morgan fingerprints, one row per molecule.

    Each bit records that some substructure is present. Distinct
    substructures can hash to the same bit, which is why these features
    predict well and explain nothing.

    Args:
        smiles: Standardised SMILES strings.
        radius: How far from each atom the substructures reach. 2 gives
            ECFP4, the usual default.
        n_bits: Length of the bit vector. Longer means fewer collisions and
            more memory.

    Returns:
        An array of shape (len(smiles), n_bits), dtype uint8. uint8 rather
        than float64 keeps 10k compounds at 20 MB instead of 160 MB.
    """
    generator = rdFingerprintGenerator.GetMorganGenerator(radius =radius, fpSize = n_bits)
    matrix = np.zeros((len(smiles), n_bits), dtype = np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        matrix[i] = generator.GetFingerprintAsNumPy(mol)
    return matrix
     