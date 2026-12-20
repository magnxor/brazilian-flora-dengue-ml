"""Funções compartilhadas: padronização de estruturas e extração de features."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors, QED
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
_lfc = rdMolStandardize.LargestFragmentChooser()
_fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

DESC_NAMES = ["MW", "LogP", "TPSA", "HBD", "HBA", "RotBonds", "AromaticRings", "QED"]


def standardize(smiles):
    """SMILES -> (mol sem sais, SMILES canônico). Devolve (None, None) se inválido."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    try:
        mol = _lfc.choose(mol)
        Chem.SanitizeMol(mol)
    except Exception:
        return None, None
    if mol.GetNumAtoms() == 0:
        return None, None
    return mol, Chem.MolToSmiles(mol, canonical=True)


def morgan_fp(mol):
    return _fpgen.GetFingerprint(mol)


def descriptors(mol):
    return [
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        rdMolDescriptors.CalcNumHBD(mol),
        rdMolDescriptors.CalcNumHBA(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        QED.qed(mol),
    ]


def featurize(smiles_list):
    """Retorna X (fp 2048 bits + 8 descritores), lista de fingerprints e matriz de descritores."""
    fps, desc = [], []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        fps.append(morgan_fp(mol))
        desc.append(descriptors(mol))
    fp_arr = np.zeros((len(fps), 2048), dtype=np.float32)
    for i, fp in enumerate(fps):
        fp_arr[i, list(fp.GetOnBits())] = 1.0
    desc = np.asarray(desc, dtype=np.float32)
    return np.hstack([fp_arr, desc]), fps, desc
