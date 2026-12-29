from rdkit import Chem 
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors 
from rdkit.Chem import rdFingerprintGenerator 
import pandas as pd
import numpy as np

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

def compute_descriptors(smiles):
    """Physicochemical descriptors, one row per molecule."""
    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        rows.append({name: func(mol) for name, func in DESCRIPTOR_FUNCTIONS.items()})
    return pd.DataFrame(rows, index = smiles)

def morgan_fingerprints(smiles, radius=2, n_bits=2048):
    """Binary Morgan fingerprints as a dense array of shape (n, n_bits)"""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius =radius, fpSize = n_bits)
    matrix = np.zeros((len(smiles), n_bits), dtype = np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        matrix[i] = generator.GetFingerprintAsNumPy(mol)
    return matrix
     