"""Why does the model miss well-known antioxidants? Check them against the training file.

For every compound in data/reference_antioxidants.csv this prints:
  * whether it is in the training file and, if so, its label (Target: 1 = active, IC50 < 50 uM),
  * otherwise the most similar training molecules and their labels,
  * the models' own probabilities,
  * a verdict: label problem (labelled inactive), model miss (labelled active, still missed),
    or not covered by the training data.

    python tools/check_reference.py --train "C:/path/Train_set_Invitro.xlsx"
    python tools/check_reference.py --train Train_set_Invitro.xlsx --holdout Test_set.xlsx
Columns are 'clean_smiles' and 'Target' as in the training scripts (override with --smiles-col, --target-col).
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from rdkit import DataStructs  # noqa: E402
from rdkit.Chem import MolToSmiles, rdFingerprintGenerator  # noqa: E402

from core.features import standardize  # noqa: E402


def load(path, smi_col, tgt_col):
    p = Path(path)
    df = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p, sep=None, engine="python")
    rows = []
    for smi, t in zip(df[smi_col], df[tgt_col]):
        if pd.isna(smi) or pd.isna(t):
            continue
        mol, _, err = standardize(str(smi))
        if err is None:
            rows.append((mol, MolToSmiles(mol, isomericSmiles=False), int(t)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--smiles-col", default="clean_smiles")
    ap.add_argument("--target-col", default="Target")
    ap.add_argument("--refs", default=str(ROOT / "data" / "reference_antioxidants.csv"))
    args = ap.parse_args()

    data = {"training": load(args.train, args.smiles_col, args.target_col)}
    if args.holdout:
        data["hold-out"] = load(args.holdout, args.smiles_col, args.target_col)
    for k, v in data.items():
        print(f"{k}: {len(v)} molecules, {sum(t for _, _, t in v)} active")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    train = data["training"]
    train_fps = [gen.GetFingerprint(m) for m, _, _ in train]

    # model probabilities (optional: needs torch + weights)
    probs = {}
    try:
        from core.predict import available_checkpoints, load_model, predict
        refs_rows = list(csv.DictReader(open(args.refs, newline="", encoding="utf-8")))
        loaded = [load_model(n) for n in available_checkpoints()]
        df = predict([(r["name"], r["smiles"]) for r in refs_rows], loaded, use_domain=False)
        for _, r in df.iterrows():
            probs[r["ID"]] = {lm.name: r[f"{lm.name}_prob"] for lm in loaded}
    except Exception as exc:  # noqa: BLE001
        print(f"(model probabilities skipped: {type(exc).__name__}: {exc})")

    print()
    for row in csv.DictReader(open(args.refs, newline="", encoding="utf-8")):
        name = row["name"]
        mol, _, err = standardize(row["smiles"])
        print("=" * 78)
        print(name)
        if err:
            print(f"  SMILES problem: {err}")
            continue
        key = MolToSmiles(mol, isomericSmiles=False)
        found = [(tag, t) for tag, rows in data.items() for _, s, t in rows if s == key]
        if found:
            for tag, t in found:
                print(f"  in {tag} set, Target = {t} ({'active' if t else 'INACTIVE, IC50 not below 50 uM'})")
        else:
            print("  not in the training/hold-out files (exact match)")
        sims = DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), train_fps)
        order = sorted(range(len(sims)), key=lambda i: -sims[i])[:5]
        print("  nearest training molecules (Tanimoto, label, SMILES):")
        for i in order:
            print(f"    {sims[i]:.2f}  {train[i][2]}  {train[i][1][:70]}")
        top10 = [train[i][2] for i in sorted(range(len(sims)), key=lambda i: -sims[i])[:10]]
        print(f"  active fraction among the 10 nearest: {sum(top10) / 10:.0%}")
        if name in probs:
            print("  model probabilities: " + ", ".join(f"{m} {p:.2f}" for m, p in probs[name].items()))
        # verdict
        if found and all(t == 0 for _, t in found):
            v = "LABEL: labelled inactive in the data (IC50 not below 50 uM), so the model learned it as inactive."
        elif found:
            v = "MODEL: labelled active but still scored low; a genuine model miss."
        elif max(sims) < 0.4:
            v = "COVERAGE: not in the data and nothing similar in training; the model is extrapolating."
        else:
            v = "COVERAGE: not in the data; predictions follow the labels of its nearest neighbours (see above)."
        print("  VERDICT:", v)


if __name__ == "__main__":
    main()
