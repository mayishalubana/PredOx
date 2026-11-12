"""Create models/domain.json: the applicability domain of the models.

The models only saw molecules like the training set. For things far outside it (for example
acetic acid or cyclohexane, which have no radical-scavenging group and are tiny) their output is
not trustworthy, and the app flags them. This script records, from the TRAINING file:
  * the size range (heavy atoms, molecular weight; 1st to 99th percentile),
  * the training molecules themselves (to measure similarity to the nearest training compound),
  * what a "low" similarity is (5th percentile of leave-one-out nearest-neighbour Tanimoto).

    python tools/make_domain.py --csv "C:/path/Train_set_Invitro.xlsx"
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import Descriptors, rdFingerprintGenerator  # noqa: E402

from core.features import standardize  # noqa: E402
from core.inputs import detect_smiles_column  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--smiles-col", default=None)
    ap.add_argument("--out", default=str(ROOT / "models" / "domain.json"))
    args = ap.parse_args()

    path = Path(args.csv)
    df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else \
        pd.read_csv(path, sep=None, engine="python")
    col = args.smiles_col or detect_smiles_column(df)
    if col is None or col not in df.columns:
        sys.exit(f"Could not find the SMILES column. Columns: {list(df.columns)}. Use --smiles-col.")

    smiles, heavy, mw = [], [], []
    for s in df[col].dropna().astype(str):
        mol, can, err = standardize(s)
        if err is not None:
            continue
        smiles.append(can)
        heavy.append(mol.GetNumHeavyAtoms())
        mw.append(Descriptors.MolWt(mol))
    smiles = list(dict.fromkeys(smiles))          # unique
    print(f"{len(smiles)} unique standardised training molecules")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    nn = []
    for i, fp in enumerate(fps):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, fps))
        sims[i] = -1.0
        nn.append(sims.max())
    nn = np.array(nn)

    domain = {
        "heavy_min": int(np.floor(np.percentile(heavy, 1))),
        "heavy_max": int(np.ceil(np.percentile(heavy, 99))),
        "mw_min": round(float(np.percentile(mw, 1)), 1),
        "mw_max": round(float(np.percentile(mw, 99)), 1),
        "nn_low": round(float(np.percentile(nn, 5)), 3),
        "train_smiles": smiles,
    }
    Path(args.out).write_text(json.dumps(domain))
    print(f"heavy atoms {domain['heavy_min']}-{domain['heavy_max']} (observed {min(heavy)}-{max(heavy)}), "
          f"MW {domain['mw_min']}-{domain['mw_max']}, low-similarity cut-off {domain['nn_low']}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
