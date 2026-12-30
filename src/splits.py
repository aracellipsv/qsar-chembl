"""Train/test splits.

A random split lets close analogues of a test compound sit in the training
set, so the model only has to interpolate inside a series it already knows.
That is not the question a project team asks. They ask whether the model
holds up on a new series. The scaffold split answers that one.
"""

from collections.abc import Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold: ring systems plus the linkers between them.

    Args:
        smiles: A standardised SMILES string.

    Returns:
        The scaffold as SMILES. Side chains are stripped, so two analogues
        that differ only in substituents collapse to the same string.
        Acyclic molecules return an empty string.
    """
    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=Chem.MolFromSmiles(smiles), includeChirality=False
    )


def scaffold_groups(smiles: Sequence[str]) -> np.ndarray:
    """Scaffold label per molecule, for use with GroupKFold.

    Args:
        smiles: Standardised SMILES strings, in the same order as the rows
            of the feature matrix and the target vector.

    Returns:
        An array of shape (len(smiles),) holding each molecule's scaffold
        SMILES. Passed to GroupKFold as `groups`, it guarantees that no
        scaffold appears in training and in testing at the same time.
    """
    return np.array([murcko_scaffold(smi) for smi in smiles])
