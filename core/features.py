"""Molecule standardisation and graph featurisation.

Follows the manuscript (Sections 2.2 and 2.3):
  * salts / counter-ions removed (largest fragment kept) and charges neutralised
  * 20 atom features, 3 bond features, 7 molecule-level descriptors
  * atom features and molecule descriptors are z-score normalised with the
    statistics of the TRAINING set; bond features are not normalised.

This module only needs RDKit and NumPy (no PyTorch).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

MAX_ATOMS = 300  # safety limit for a public web server

ATOM_FEATURE_NAMES = [
    "atomic_number", "degree", "formal_charge", "radical_electrons", "is_aromatic",
    "explicit_valence", "implicit_valence", "total_valence",
    "num_implicit_Hs", "hybridization", "num_total_Hs",
    "in_ring", "in_ring_3", "in_ring_4", "in_ring_5", "in_ring_6", "in_ring_7",
    "chiral_tag", "atomic_mass", "crippen_logp_isolated_atom",
]
MOL_FEATURE_NAMES = [
    "mol_weight", "logP", "TPSA", "rotatable_bonds", "num_rings", "HBD", "HBA",
]
BOND_FEATURE_NAMES = ["bond_order", "is_conjugated", "in_ring"]

ATOM_DIM = len(ATOM_FEATURE_NAMES)   # 20
EDGE_DIM = len(BOND_FEATURE_NAMES)   # 3
MOL_DIM = len(MOL_FEATURE_NAMES)     # 7

_chooser = rdMolStandardize.LargestFragmentChooser()
_uncharger = rdMolStandardize.Uncharger()


# --------------------------------------------------------------------------- #
# Standardisation
# --------------------------------------------------------------------------- #
def standardize(smiles: str):
    """Parse and standardise a SMILES string.

    Returns (mol, canonical_smiles, error). On failure mol/canonical are None.
    """
    if smiles is None or not str(smiles).strip():
        return None, None, "Empty SMILES"
    smiles = str(smiles).strip()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, "Invalid SMILES (RDKit could not parse it)"
    try:
        mol = _chooser.choose(mol)          # keep the largest fragment (drops salts)
        mol = _uncharger.uncharge(mol)      # neutralise formal charges
        Chem.SanitizeMol(mol)
    except Exception as exc:  # noqa: BLE001
        return None, None, f"Standardisation failed: {exc}"
    n = mol.GetNumAtoms()
    if n == 0:
        return None, None, "Structure has no atoms"
    if n > MAX_ATOMS:
        return None, None, f"Too large ({n} atoms; limit {MAX_ATOMS})"
    if mol.GetNumBonds() == 0:
        return None, None, "Single atom / ion (no bonds): not supported by graph models"
    return mol, Chem.MolToSmiles(mol), None


# --------------------------------------------------------------------------- #
# Feature scaler (training-set statistics)
# --------------------------------------------------------------------------- #
@dataclass
class Scaler:
    atom_mean: np.ndarray
    atom_std: np.ndarray
    mol_mean: np.ndarray
    mol_std: np.ndarray

    @staticmethod
    def identity() -> "Scaler":
        return Scaler(np.zeros(ATOM_DIM), np.ones(ATOM_DIM), np.zeros(MOL_DIM), np.ones(MOL_DIM))

    @staticmethod
    def from_dict(d: dict) -> "Scaler":
        def arr(key, n):
            a = np.asarray(d[key], dtype=np.float32).reshape(-1)
            if a.size != n:
                raise ValueError(f"scaler '{key}' has {a.size} values, expected {n}")
            return a

        sc = Scaler(arr("atom_mean", ATOM_DIM), arr("atom_std", ATOM_DIM),
                    arr("mol_mean", MOL_DIM), arr("mol_std", MOL_DIM))
        sc.atom_std = np.where(sc.atom_std < 1e-8, 1.0, sc.atom_std)
        sc.mol_std = np.where(sc.mol_std < 1e-8, 1.0, sc.mol_std)
        return sc

    @staticmethod
    def from_json(path: Path) -> "Scaler":
        return Scaler.from_dict(json.loads(Path(path).read_text()))


# --------------------------------------------------------------------------- #
# Featurisation
# --------------------------------------------------------------------------- #
def _explicit_valence(a) -> int:
    try:
        return a.GetValence(Chem.ValenceType.EXPLICIT)   # RDKit >= 2024.09
    except AttributeError:
        return a.GetExplicitValence()


def _implicit_valence(a) -> int:
    try:
        return a.GetValence(Chem.ValenceType.IMPLICIT)
    except AttributeError:
        return a.GetImplicitValence()


_CRIPPEN_ISOLATED = {}


def _isolated_atom_logp(symbol: str) -> float:
    """Crippen logP of the lone bracket atom, e.g. '[C]' (exactly as in the training code:
    CalcCrippenDescriptors(MolFromSmiles('[X]'))[0]). It depends on the element only."""
    if symbol not in _CRIPPEN_ISOLATED:
        m = Chem.MolFromSmiles(f"[{symbol}]")
        _CRIPPEN_ISOLATED[symbol] = (
            float(rdMolDescriptors.CalcCrippenDescriptors(m)[0]) if m is not None else 0.0)
    return _CRIPPEN_ISOLATED[symbol]


def atom_features(mol) -> np.ndarray:
    """(N, 20) raw atom feature matrix, in the same order as the training scripts."""
    rows = []
    for a in mol.GetAtoms():
        rows.append([
            a.GetAtomicNum(),
            a.GetDegree(),
            a.GetFormalCharge(),
            a.GetNumRadicalElectrons(),
            int(a.GetIsAromatic()),
            _explicit_valence(a),
            _implicit_valence(a),
            a.GetTotalValence(),
            a.GetNumImplicitHs(),
            int(a.GetHybridization()),
            a.GetTotalNumHs(),
            int(a.IsInRing()),
            *[int(a.IsInRingSize(k)) for k in (3, 4, 5, 6, 7)],
            int(a.GetChiralTag()),
            a.GetMass(),
            _isolated_atom_logp(a.GetSymbol()),
        ])
    return np.asarray(rows, dtype=np.float32)


def bond_features(mol):
    """Directed edge index (2, 2E) and raw edge features (2E, 3)."""
    src, dst, feats = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = [b.GetBondTypeAsDouble(), int(b.GetIsConjugated()), int(b.IsInRing())]
        src += [i, j]
        dst += [j, i]
        feats += [f, f]
    if not src:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, EDGE_DIM), dtype=np.float32)
    return np.asarray([src, dst], dtype=np.int64), np.asarray(feats, dtype=np.float32)


def mol_descriptors(mol) -> np.ndarray:
    """(7,) raw molecule-level descriptors."""
    return np.asarray([
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol),
        rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcNumHBD(mol),
        rdMolDescriptors.CalcNumHBA(mol),
    ], dtype=np.float32)


def featurize(mol, scaler: Optional[Scaler] = None) -> dict:
    """Return numpy arrays for one standardised molecule, scaled with `scaler`."""
    scaler = scaler or Scaler.identity()
    x = (atom_features(mol) - scaler.atom_mean) / scaler.atom_std
    edge_index, edge_attr = bond_features(mol)
    m = (mol_descriptors(mol) - scaler.mol_mean) / scaler.mol_std
    return {
        "x": x.astype(np.float32),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "mol_feat": m.astype(np.float32).reshape(1, MOL_DIM),
    }
