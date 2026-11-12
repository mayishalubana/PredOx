"""Find the network options (activation, norm, pooling, attention heads, ...) that
reproduce the probabilities published in the manuscript.

The trained weights fix the layer sizes but not details such as the activation
function or pooling type. This script builds every combination listed in
core/models.py (SEARCH_SPACE) with each of your weights, scores the reference
molecules below, and keeps the combination whose probabilities are closest to the
values in Tables 3.6 and 3.7 of the manuscript.

Needs: models/*.pt and models/scaler.json (see tools/make_scaler.py).

    python tools/calibrate_models.py                 # all models found in models/
    python tools/calibrate_models.py --models GAT GCN

Result: models/options.json (only written for a model whose best match is within --tol).
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

from core.features import featurize, standardize  # noqa: E402
from core.models import MODEL_NAMES, SEARCH_SPACE, build_model  # noqa: E402
from core.predict import (MODELS_DIR, _to_data, available_checkpoints,  # noqa: E402
                          checkpoint_path, read_checkpoint, resolve_scaler)

# Reference probabilities from the manuscript (Tables 3.6 / 3.7).
# Column order: GAT, GCN, GCL, AdaptGNN, TGCN. Stereo-free molecules only.
REFERENCE = {
    "gallic acid":        ("O=C(O)c1cc(O)c(O)c(O)c1",                  (0.786, 0.809, 0.719, 0.646, 0.352)),
    "ethyl gallate":      ("CCOC(=O)c1cc(O)c(O)c(O)c1",                (0.766, 0.704, 0.793, 0.842, 0.841)),
    "hexyl gallate":      ("CCCCCCOC(=O)c1cc(O)c(O)c(O)c1",            (0.894, 0.681, 0.859, 0.917, 0.913)),
    "dodecyl gallate":    ("CCCCCCCCCCCCOC(=O)c1cc(O)c(O)c(O)c1",      (0.913, 0.669, 0.820, 0.919, 0.918)),
    "resveratrol":        ("Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1",             (0.712, 0.738, 0.607, 0.702, 0.879)),
    "luteolin":           ("O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",  (0.633, 0.845, 0.759, 0.683, 0.546)),
    "catechol":           ("Oc1ccccc1O",                               (0.598, 0.652, 0.713, 0.622, 0.637)),
    "ferulic acid":       ("COc1cc(C=CC(=O)O)ccc1O",                   (0.367, 0.699, 0.577, 0.703, 0.161)),
    "sinapinic acid":     ("COc1cc(C=CC(=O)O)cc(OC)c1O",               (0.510, 0.712, 0.722, 0.804, 0.392)),
    "3,4,5-trimethoxycinnamic acid": ("COc1cc(C=CC(=O)O)cc(OC)c1OC",   (0.403, 0.620, 0.673, 0.722, 0.481)),
}
COLUMN = {"GAT": 0, "GCN": 1, "GCL": 2, "AdaptGNN": 3, "TGCN": 4}


def variants(name, wide=False):
    space = SEARCH_SPACE[name]
    if not wide:   # the training scripts fix everything except TGCN's head count
        space = {k: (v if (name == "TGCN" and k == "heads") else v[:1]) for k, v in space.items()}
    keys = list(space)
    for combo in itertools.product(*(space[k] for k in keys)):   # first values = defaults first
        opt = dict(zip(keys, combo))
        # options that have no effect in some settings: keep one representative
        if opt.get("adapter") == "none" and opt.get("adapter_form") != space["adapter_form"][0]:
            continue
        yield opt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=None)
    ap.add_argument("--tol", type=float, default=0.006,
                    help="accept a match if the largest error is below this (tables show 3 decimals)")
    ap.add_argument("--top", type=int, default=5, help="how many best combinations to print")
    ap.add_argument("--wide", action="store_true", help="also try every other option combination")
    args = ap.parse_args()

    names = args.models or available_checkpoints()
    if not names:
        sys.exit(f"No weight files found in {MODELS_DIR}")

    mols, labels = [], []
    for label, (smi, _) in REFERENCE.items():
        mol, _, err = standardize(smi)
        if err:
            sys.exit(f"reference molecule {label} failed: {err}")
        mols.append(mol)
        labels.append(label)

    opts_path = Path(MODELS_DIR) / "options.json"
    saved = json.loads(opts_path.read_text()) if opts_path.exists() else {}
    summary = []

    for name in names:
        path = checkpoint_path(name)
        sd, scaler_d = read_checkpoint(path)
        scaler = resolve_scaler(MODELS_DIR, scaler_d)
        batch = Batch.from_data_list([_to_data(featurize(m, scaler)) for m in mols])
        ref = np.array([REFERENCE[l][1][COLUMN[name]] for l in labels])

        results, first_error, n_try = [], None, 0
        t0 = time.time()
        total = sum(1 for _ in variants(name, args.wide))
        print(f"\n=== {name}: testing {total} option combinations on {len(mols)} molecules")
        for opt in variants(name, args.wide):
            n_try += 1
            try:
                model = build_model(name, sd, opt)
                with torch.no_grad():
                    p = torch.sigmoid(model(batch)).numpy().astype(np.float64)
            except Exception as exc:  # noqa: BLE001
                first_error = first_error or f"{type(exc).__name__}: {exc}"
                continue
            if not np.all(np.isfinite(p)):
                continue
            err = np.abs(p - ref)
            results.append((float(err.mean()), float(err.max()), opt, p))
            if n_try % 200 == 0:
                print(f"    {n_try}/{total} done ({time.time() - t0:.0f}s)")

        if not results:
            print(f"  no combination could be evaluated. First error: {first_error}")
            summary.append((name, None, None, "FAILED"))
            continue

        results.sort(key=lambda r: (r[0], r[1]))
        best_mae, best_max, best_opt, best_p = results[0]
        ties = [r for r in results if abs(r[0] - best_mae) < 1e-4]
        print(f"  best mean abs error {best_mae:.4f}, largest {best_max:.4f}")
        for mae, mx, opt, _ in results[:args.top]:
            print(f"    MAE {mae:.4f}  max {mx:.4f}  {opt}")
        print("  molecule            reference   model")
        for l, r, p in zip(labels, ref, best_p):
            print(f"    {l:28s}{r:7.3f}  {p:7.3f}")

        ok = best_max <= args.tol
        if ok:
            saved[name] = best_opt
            if len(ties) > 1:
                print(f"  note: {len(ties)} combinations are equally good on these molecules; "
                      "the first (most common) one is kept.")
        summary.append((name, best_mae, best_max, "MATCH" if ok else "NO MATCH"))

    opts_path.write_text(json.dumps(saved, indent=2))
    print(f"\nwrote {opts_path}")
    print("\nSummary")
    print(f"  {'model':10s}{'mean err':>10s}{'max err':>10s}  result")
    for name, mae, mx, status in summary:
        a = f"{mae:.4f}" if mae is not None else "-"
        b = f"{mx:.4f}" if mx is not None else "-"
        print(f"  {name:10s}{a:>10s}{b:>10s}  {status}")
    print("\nNO MATCH means no tested combination reproduces the manuscript values. Likely causes: "
          "the scaler (wrong training set), a different atom/bond feature encoding, or a different "
          "forward pass. Send this output and the model's forward() code.")


if __name__ == "__main__":
    main()
