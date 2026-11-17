"""Loading the trained models and running ensemble predictions."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs
from rdkit.Chem import Descriptors, MolFromSmarts, MolFromSmiles, MolToSmiles, rdFingerprintGenerator
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from .features import Scaler, featurize, standardize
from .models import MODEL_NAMES, build_model, reference_state_dict

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
THRESHOLD = 0.5          # class 1 (antioxidant) if probability >= 0.5, as in the manuscript
# Main models (default selection on the Predict page): AdaptGNN, GAT and TGCN. GCN and GCL are
# optional extras the user can add; at least MIN_MODELS models must always be run.
BEST_MODELS = ["AdaptGNN", "GAT", "TGCN"]
MIN_MODELS = 3


@dataclass
class LoadedModel:
    name: str
    model: torch.nn.Module
    scaler: Scaler
    source: str          # "checkpoint" or "demo"


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def checkpoint_path(name: str, models_dir: Path = MODELS_DIR) -> Path:
    """models/<name>.pt or models/<name>.pth (the .pt path if neither exists)."""
    for ext in (".pt", ".pth"):
        p = Path(models_dir) / f"{name}{ext}"
        if p.exists():
            return p
    return Path(models_dir) / f"{name}.pt"


def available_checkpoints(models_dir: Path = MODELS_DIR) -> List[str]:
    return [n for n in MODEL_NAMES if checkpoint_path(n, models_dir).exists()]


def read_checkpoint(path: Path):
    """Return (state_dict, scaler_dict_or_None) from a plain or wrapped checkpoint."""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    scaler_d = None
    if isinstance(raw, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in raw and isinstance(raw[key], dict):
                scaler_d = raw.get("scaler")
                raw = raw[key]
                break
    if not isinstance(raw, dict):
        raise ValueError(f"{Path(path).name} is not a state dict (got {type(raw).__name__})")
    return {k.removeprefix("module."): v for k, v in raw.items()}, scaler_d


def load_options(models_dir: Path = MODELS_DIR) -> dict:
    p = Path(models_dir) / "options.json"
    return json.loads(p.read_text()) if p.exists() else {}


def resolve_scaler(models_dir: Path = MODELS_DIR, scaler_d: Optional[dict] = None) -> Scaler:
    if scaler_d is not None:
        return Scaler.from_dict(scaler_d)
    p = Path(models_dir) / "scaler.json"
    if p.exists():
        return Scaler.from_json(p)
    raise FileNotFoundError(
        "models/scaler.json is missing. It holds the training-set mean and standard deviation "
        "of the features. Create it with: python tools/make_scaler.py --csv <training CSV>"
    )


def load_model(name: str, models_dir: Path = MODELS_DIR, demo: bool = False) -> LoadedModel:
    """Load a trained model. demo=True builds a randomly initialised network with the same
    layer shapes (interface testing only; its outputs are meaningless)."""
    if demo:
        model = build_model(name, reference_state_dict(name))
        return LoadedModel(name, model, Scaler.identity(), "demo")

    path = checkpoint_path(name, models_dir)
    if not path.exists():
        raise FileNotFoundError(f"Missing weights file: {path}")
    sd, scaler_d = read_checkpoint(path)
    model = build_model(name, sd, load_options(models_dir).get(name))
    return LoadedModel(name, model, resolve_scaler(models_dir, scaler_d), "checkpoint")


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def _to_data(f: dict) -> Data:
    return Data(
        x=torch.from_numpy(f["x"]),
        edge_index=torch.from_numpy(f["edge_index"]),
        edge_attr=torch.from_numpy(f["edge_attr"]),
        mol_feat=torch.from_numpy(f["mol_feat"]),   # (1, 7) -> (B, 7) after batching
    )


_DOMAIN_CACHE: dict = {}
# Used when models/domain.json does not exist: only very small molecules (such as acetic acid or
# methanol) are rejected. Run tools/make_domain.py for the proper, data-based check.
FALLBACK_DOMAIN = {"fallback": True, "heavy_min": 6, "heavy_max": 10_000, "mw_min": 0.0,
                   "mw_max": 1e9, "nn_low": 0.0, "_fps": []}


def load_domain(models_dir: Path = MODELS_DIR) -> Optional[dict]:
    """Applicability-domain info from models/domain.json (see tools/make_domain.py), or None."""
    p = Path(models_dir) / "domain.json"
    if not p.exists():
        return None
    key = (str(p), p.stat().st_mtime)
    if key not in _DOMAIN_CACHE:
        d = json.loads(p.read_text())
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        d["_gen"] = gen
        d["_fps"] = [gen.GetFingerprint(MolFromSmiles(s)) for s in d.get("train_smiles", [])]
        _DOMAIN_CACHE.clear()
        _DOMAIN_CACHE[key] = d
    return _DOMAIN_CACHE[key]


def _domain_check(mol, domain: dict):
    """Return (note, outside) for one standardised molecule. `outside` = size outside the training
    range (predictions unreliable). A low similarity to every training molecule only adds a note."""
    notes, outside = [], False
    n = mol.GetNumHeavyAtoms()
    mw = Descriptors.MolWt(mol)
    if n < domain["heavy_min"] or n > domain["heavy_max"] or mw < domain["mw_min"] or mw > domain["mw_max"]:
        outside = True
        if domain.get("fallback"):
            notes.append(f"too small for the models ({n} heavy atoms; at least {domain['heavy_min']} needed)")
        else:
            notes.append(f"size outside training range ({n} heavy atoms; training {domain['heavy_min']}"
                         f"\u2013{domain['heavy_max']})")
    if domain.get("_fps"):
        sim = max(DataStructs.BulkTanimotoSimilarity(domain["_gen"].GetFingerprint(mol), domain["_fps"]))
        if sim < domain["nn_low"]:
            notes.append(f"low similarity to training set (max Tanimoto {sim:.2f})")
    return "; ".join(notes), outside


# Functional groups that let a molecule donate a hydrogen atom or electron (radical scavenging).
# A molecule with none of them is still scored, but flagged as a low-confidence prediction.
_MOTIF_SMARTS = {
    "phenol OH": "[OX2H]c", "thiol": "[SX2H]", "aromatic amine NH": "[NX3;H1,H2]c",
    "selenium/tellurium": "[Se,Te]", "sulfur": "[#16]", "enol/ene-diol": "[OX2H]C=C",
    "long conjugated polyene": "C=CC=CC=CC=C", "hydroxylamine/hydrazine": "[NX3;H1,H2][OX2H,NX3]",
}
_MOTIFS: dict = {}


def _motif_note(mol) -> str:
    if not _MOTIFS:
        _MOTIFS.update({k: MolFromSmarts(v) for k, v in _MOTIF_SMARTS.items()})
    if any(mol.HasSubstructMatch(q) for q in _MOTIFS.values()):
        return ""
    return ("no typical antioxidant group (phenol OH, thiol, aromatic NH, S/Se/Te, enol, polyene): "
            "low confidence")


REFERENCE_FILE = Path(__file__).resolve().parent.parent / "data" / "reference_antioxidants.csv"
_REFERENCES: dict = {}


def load_references(path: Path = REFERENCE_FILE) -> dict:
    """Established antioxidants (data/reference_antioxidants.csv: columns name, smiles), keyed by
    standardised, stereo-free canonical SMILES. Add your own rows to extend the list."""
    if not _REFERENCES and Path(path).exists():
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                mol, _, err = standardize(row.get("smiles", ""))
                if err is None:
                    _REFERENCES[MolToSmiles(mol, isomericSmiles=False)] = row.get("name", "reference")
    return _REFERENCES


def _consensus(votes: int, n: int) -> str:
    if votes * 2 > n:
        return "Antioxidant"
    if votes * 2 < n:
        return "Non-antioxidant"
    return "Tie (uncertain)"


def predict(
    entries: Sequence[Tuple[str, str]],
    models: Sequence[LoadedModel],
    threshold: float = THRESHOLD,
    batch_size: int = 64,
    progress: Optional[Callable[[float, str], None]] = None,
    use_domain: bool = True,
) -> pd.DataFrame:
    """Predict antioxidant probability for (id, smiles) pairs with every model.

    Returns one row per input, in input order, with per-model probability and
    class, plus number of class-1 votes, mean probability and consensus.
    """
    if len(models) < MIN_MODELS:
        raise ValueError(f"At least {MIN_MODELS} models are required (got {len(models)}).")

    rows, mols, valid_idx = [], [], []
    for k, (mol_id, smi) in enumerate(entries):
        mol, canonical, err = standardize(smi)
        rows.append({
            "ID": mol_id,
            "Input_SMILES": smi,
            "Standardised_SMILES": canonical or "",
            "Status": "OK" if err is None else err,
        })
        if err is None:
            mols.append(mol)
            valid_idx.append(k)

    n_total = len(rows)
    probs = np.full((n_total, len(models)), np.nan, dtype=np.float64)

    for mi, lm in enumerate(models):
        if progress:
            progress(mi / len(models), f"Running {lm.name} ({mi + 1}/{len(models)})")
        if mols:
            data_list = [_to_data(featurize(m, lm.scaler)) for m in mols]
            loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
            out = []
            with torch.no_grad():
                for batch in loader:
                    out.append(torch.sigmoid(lm.model(batch)).cpu().numpy())
            probs[valid_idx, mi] = np.concatenate(out)
    if progress:
        progress(1.0, "Done")

    df = pd.DataFrame(rows)
    ok = (df["Status"] == "OK").to_numpy()
    n_models = len(models)

    class_hits = np.nan_to_num(probs, nan=-1.0) >= threshold      # NaN -> not a vote
    for mi, lm in enumerate(models):
        df[f"{lm.name}_prob"] = np.round(probs[:, mi], 4)
        cls = np.where(ok, class_hits[:, mi].astype(float), np.nan)
        df[f"{lm.name}_class"] = pd.array(cls, dtype="Int64")

    votes = class_hits.sum(axis=1)
    prob_cols = [f"{lm.name}_prob" for lm in models]
    df["Models_used"] = n_models
    df["Votes_class1"] = pd.array(np.where(ok, votes, np.nan), dtype="Int64")
    df["Mean_probability"] = df[prob_cols].mean(axis=1).round(4)
    df["Consensus"] = [
        _consensus(int(v), n_models) if o else "Invalid input" for v, o in zip(votes, ok)
    ]
    domain = (load_domain() or FALLBACK_DOMAIN) if use_domain else None
    notes = [""] * n_total
    if use_domain:
        for k, mol in zip(valid_idx, mols):
            parts = []
            note, outside = _domain_check(mol, domain)
            if note:
                parts.append(note)
            if outside:
                df.loc[k, "Consensus"] = "Outside domain (unreliable)"
            motif = _motif_note(mol)
            if motif:
                parts.append(motif)
                if df.loc[k, "Consensus"] == "Antioxidant":
                    df.loc[k, "Consensus"] = "Low confidence (no antioxidant group)"
            notes[k] = "; ".join(parts)
    refs = load_references() if use_domain else {}
    for k, mol in zip(valid_idx, mols):
        name = refs.get(MolToSmiles(mol, isomericSmiles=False))
        if name:
            df.loc[k, "Consensus"] = "Known antioxidant (literature)"
            notes[k] = (f"reference antioxidant: {name}. Established in the literature; the model "
                        "columns show the model's own call, which uses an IC50 < 50 \u00b5M cut-off"
                        + (f"; {notes[k]}" if notes[k] else ""))
    df["Domain_note"] = notes
    return df
