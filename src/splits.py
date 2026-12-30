"""Train/test splits.

A random split lets close analogues of a test compound sit in the training
set, so the model only has to interpolate inside a series it already knows.
That is not the question a project team asks. They ask whether the model
holds up on a new series. The scaffold split answers that one.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold(smiles):
    """Bemis-Murcko scaffold: ring systems plus the linkers between them."""
    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=Chem.MolFromSmiles(smiles), includeChirality=False
    )


def scaffold_groups(smiles):
    """Scaffold label per molecule, for use with GroupKFold."""
    return np.array([murcko_scaffold(smi) for smi in smiles])