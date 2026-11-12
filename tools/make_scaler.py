"""Create models/scaler.json: training-set mean and standard deviation of the features.

The trained networks were fed z-scored features (manuscript Section 2.3), so the app must
scale new molecules with the SAME statistics. Run this on the file that holds the
molecules the models were trained on (the 3,744 training compounds if the scaler was
fitted on the training split only; the full 4,681 if it was fitted on all of them).

    python tools/make_scaler.py --csv path/to/training_set.csv
    python tools/make_scaler.py --csv train.csv --smiles-col canonical_smiles

Atom features: mean / std over ALL ATOMS of all training molecules.
Molecule descriptors: mean / std over MOLECULES. (sample std, ddof=1, like torch.std in the training scripts)
Molecules are standardised first (largest fragment, neutralised), as in training.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from core.features import (ATOM_FEATURE_NAMES, MOL_FEATURE_NAMES, atom_features,  # noqa: E402
                           mol_descriptors, standardize)
from core.inputs import detect_smiles_column  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", required=True, help="CSV / TSV / XLSX with a SMILES column")
    ap.add_argument("--smiles-col", default=None, help="name of the SMILES column (auto-detected)")
    ap.add_argument("--out", default=str(ROOT / "models" / "scaler.json"))
    args = ap.parse_args()

    path = Path(args.csv)
    df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else \
        pd.read_csv(path, sep=None, engine="python")
    col = args.smiles_col or detect_smiles_column(df)
    if col is None or col not in df.columns:
        sys.exit(f"Could not find the SMILES column. Columns are: {list(df.columns)}. "
                 "Use --smiles-col NAME.")

    atoms, mols, bad = [], [], 0
    for smi in df[col].dropna().astype(str):
        mol, _, err = standardize(smi)
        if err is not None:
            bad += 1
            continue
        atoms.append(atom_features(mol))
        mols.append(mol_descriptors(mol))
    if not mols:
        sys.exit("No valid molecules found.")

    A = np.vstack(atoms).astype(np.float64)
    M = np.vstack(mols).astype(np.float64)
    scaler = {
        "atom_mean": A.mean(axis=0).tolist(), "atom_std": A.std(axis=0, ddof=1).tolist(),
        "mol_mean": M.mean(axis=0).tolist(), "mol_std": M.std(axis=0, ddof=1).tolist(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scaler, indent=2))

    print(f"{len(mols)} molecules, {A.shape[0]} atoms used ({bad} rows skipped as invalid)")
    print(f"wrote {out}\n")
    print(f"{'atom feature':24s}{'mean':>12s}{'std':>12s}")
    for n, m, s in zip(ATOM_FEATURE_NAMES, scaler["atom_mean"], scaler["atom_std"]):
        print(f"{n:24s}{m:12.4f}{s:12.4f}" + ("   (constant: left unscaled)" if s < 1e-8 else ""))
    print(f"\n{'molecule descriptor':24s}{'mean':>12s}{'std':>12s}")
    for n, m, s in zip(MOL_FEATURE_NAMES, scaler["mol_mean"], scaler["mol_std"]):
        print(f"{n:24s}{m:12.4f}{s:12.4f}")


if __name__ == "__main__":
    main()
