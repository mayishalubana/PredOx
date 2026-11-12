"""End-to-end check of the prediction pipeline with random (demo) weights.

Run from the project folder:   python tests/smoke_test.py

It does not need trained weights: it verifies that featurisation, all five
architectures, batching and the result table work together. Once you have put
your trained checkpoints in models/, run it with --real to test those instead.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.features import ATOM_DIM, EDGE_DIM, MOL_DIM, featurize, standardize  # noqa: E402
from core.inputs import parse_text_entries  # noqa: E402
from core.models import MODEL_NAMES  # noqa: E402
from core.predict import BEST_MODELS, available_checkpoints, load_model, predict  # noqa: E402

use_real = "--real" in sys.argv

ENTRIES = parse_text_entries(
    """
O=C(O)c1cc(O)c(O)c(O)c1 gallic_acid
Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1 resveratrol
CC(=O)[O-].[Na+] sodium_acetate
[Na+] lone_ion
C ethane_like_single_atom
C1CCCCC1 cyclohexane
not_a_smiles bad_one
"""
)

# 1. featurisation shapes
mol, can, err = standardize("CC(=O)[O-].[Na+]")
assert err is None and can == "CC(=O)O", (can, err)     # salt removed, neutralised
f = featurize(mol)
assert f["x"].shape == (mol.GetNumAtoms(), ATOM_DIM)
assert f["edge_attr"].shape[1] == EDGE_DIM and f["mol_feat"].shape == (1, MOL_DIM)
assert standardize("not_a_smiles")[2] is not None
print("featurisation OK")

# 2. all five models, then different subsets
names = available_checkpoints() if use_real else MODEL_NAMES
assert len(names) >= 3, "need at least 3 models"
loaded = [load_model(n, demo=not use_real) for n in names]
df = predict(ENTRIES, loaded)
print(df[["ID", "Status", "Consensus", "Votes_class1", "Mean_probability"]].to_string(index=False))

assert len(df) == len(ENTRIES)
for bad in ("bad_one", "lone_ion", "ethane_like_single_atom"):
    assert (df.loc[df["ID"] == bad, "Consensus"] == "Invalid input").all(), bad
valid = df[df["Status"] == "OK"]
assert valid["Mean_probability"].between(0, 1).all()
for lm in loaded:
    assert valid[f"{lm.name}_prob"].between(0, 1).all()

df3 = predict(ENTRIES, [lm for lm in loaded if lm.name in BEST_MODELS])
assert df3["Models_used"].iloc[0] == 3

try:
    predict(ENTRIES, loaded[:2])
    raise SystemExit("FAILED: fewer than 3 models should be rejected")
except ValueError:
    pass
print("\nAll smoke tests passed.")
