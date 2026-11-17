"""Prediction page: SMILES text box or batch upload -> predictions from the three best-performing GNNs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

from core.inputs import (detect_smiles_column, load_batch_file, parse_text_entries,
                         table_to_entries)
from core.models import MODEL_NAMES
from core.predict import (BEST_MODELS, MIN_MODELS, THRESHOLD, available_checkpoints, checkpoint_path,
                          load_model, predict)

st.set_page_config(page_title="Predict | Antioxidant GNN", page_icon="🧪", layout="wide")

MAX_MOLECULES = 5000
EXAMPLE_TEXT = """\
O=C(O)c1cc(O)c(O)c(O)c1 gallic_acid
CCOC(=O)c1cc(O)c(O)c(O)c1 ethyl_gallate
Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1 resveratrol
O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12 luteolin
Oc1ccccc1O catechol
CC(=O)[O-].[Na+] sodium_acetate_salt_example
C1CCCCC1 cyclohexane
not_a_smiles invalid_example
"""


def _fill_example():
    st.session_state["smiles_text"] = EXAMPLE_TEXT


@st.cache_resource(show_spinner=False)
def get_model(name: str, demo: bool, mtime: float):
    """Cached model loader; `mtime` makes the cache refresh when a weights file changes."""
    try:
        return load_model(name, demo=demo), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# Sidebar: model selection
# --------------------------------------------------------------------------- #
st.title("Predict antioxidant activity")

real = available_checkpoints()
demo = False

missing_main = [m for m in BEST_MODELS if m not in real]

with st.sidebar:
    st.header("Models")
    if missing_main:
        st.warning(f"Missing weights in `models/`: {', '.join(m + '.pt' for m in missing_main)}. "
                   "See `models/README.md`.")
        demo = st.toggle(
            "Demo mode (random, untrained weights)",
            value=False,
            help="Only for testing the interface. The predictions are meaningless.",
        )
    options = MODEL_NAMES if demo else real
    selected = st.multiselect(
        f"Models to run (at least {MIN_MODELS})",
        options=options,
        default=[m for m in BEST_MODELS if m in options],
        help="Default: the three main models (" + ", ".join(BEST_MODELS) + "). GCN and GCL "
             "are optional extras; add them if you want their predictions as well.",
    )
    st.caption("Main models: " + ", ".join(BEST_MODELS) + ". GCN and GCL are optional.")
    st.caption("Weights found: " + ", ".join(real) if real else "Weights found: none")
    st.caption(f"Class 1 (antioxidant) if probability ≥ {THRESHOLD}, as in the study.")

if demo:
    st.error("DEMO MODE: models have random weights. Results are NOT real predictions.")

models_ok = len(selected) >= MIN_MODELS
if not models_ok:
    st.warning(f"Select at least {MIN_MODELS} models in the sidebar to run a prediction.")

# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
entries = None
tab_text, tab_file = st.tabs(["Paste SMILES", "Upload batch file"])

with tab_text:
    st.text_area(
        "SMILES (one molecule per line, optional name after the SMILES)",
        key="smiles_text",
        height=180,
        placeholder="O=C(O)c1cc(O)c(O)c(O)c1 gallic_acid",
    )
    c1, c2, _ = st.columns([1, 1, 4])
    c1.button("Predict", type="primary", key="run_text", disabled=not models_ok)
    c2.button("Load example", on_click=_fill_example)
    if st.session_state.get("run_text"):
        entries = parse_text_entries(st.session_state.get("smiles_text", ""))

with tab_file:
    st.write("Accepted: CSV, TSV, TXT/SMI (one SMILES per line) or XLSX.")
    example_path = ROOT / "data" / "example_smiles.csv"
    if example_path.exists():
        st.download_button("Download an example file", example_path.read_bytes(),
                           file_name="example_smiles.csv", mime="text/csv")
    upload = st.file_uploader("Batch file", type=["csv", "tsv", "txt", "smi", "xlsx", "xls"])
    if upload is not None:
        try:
            table = load_batch_file(upload.getvalue(), upload.name)
        except Exception as exc:  # noqa: BLE001
            table = None
            st.error(f"Could not read the file: {exc}")
        if table is not None:
            if table.empty:
                st.warning("The file contains no rows.")
            else:
                st.caption(f"{len(table)} rows, {len(table.columns)} columns. Preview:")
                st.dataframe(table.head(5), hide_index=True, width="stretch")
                cols = list(table.columns)
                guess = detect_smiles_column(table)
                smiles_col = st.selectbox(
                    "SMILES column", cols, index=cols.index(guess) if guess in cols else 0
                )
                id_choice = st.selectbox("Name / ID column (optional)", ["(none)"] + cols)
                if st.button("Predict", type="primary", key="run_file", disabled=not models_ok):
                    entries = table_to_entries(
                        table, smiles_col, None if id_choice == "(none)" else id_choice
                    )

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
if entries is not None:
    if not entries:
        st.warning("No SMILES found in the input.")
    elif len(entries) > MAX_MOLECULES:
        st.error(f"{len(entries)} molecules submitted; the limit is {MAX_MOLECULES} per run. "
                 "Please split the file.")
    else:
        loaded, problems = [], []
        with st.spinner("Loading models..."):
            for name in selected:
                path = checkpoint_path(name)
                mtime = path.stat().st_mtime if path.exists() else 0.0
                lm, err = get_model(name, demo, mtime)
                if lm is None:
                    problems.append(f"{name}: {err}")
                else:
                    loaded.append(lm)
        for msg in problems:
            st.error(f"Could not load {msg}")
        if len(loaded) < MIN_MODELS:
            st.error(f"Only {len(loaded)} model(s) could be loaded; at least {MIN_MODELS} "
                     "are needed. See `models/README.md` for the expected checkpoint format.")
        else:
            bar = st.progress(0.0, text="Starting...")
            try:
                result = predict(entries, loaded,
                                 progress=lambda f, t: bar.progress(min(f, 1.0), text=t))
                st.session_state["results"] = result
                st.session_state["results_models"] = [m.name for m in loaded]
                st.session_state["results_demo"] = demo
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
            finally:
                bar.empty()

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
df = st.session_state.get("results")
if df is not None:
    used = st.session_state["results_models"]
    st.divider()
    st.header("Results")
    if st.session_state.get("results_demo"):
        st.error("These results come from randomly initialised demo models and are NOT "
                 "meaningful predictions.")

    ok = df["Status"] == "OK"
    n_pos = int((df["Consensus"] == "Antioxidant").sum())
    m1, m2, m3, m4 = st.columns(4)
    n_dom = (int(((df["Domain_note"] != "") & ~df["Domain_note"].str.startswith("reference antioxidant")).sum())
             if "Domain_note" in df else 0)
    m1.metric("Molecules submitted", len(df))
    m2.metric("Valid", int(ok.sum()))
    m3.metric("Invalid", int((~ok).sum()))
    m4.metric("Consensus antioxidant", n_pos)
    st.caption(f"Models used ({len(used)}): {', '.join(used)}. Consensus = majority vote of "
               "the models run (a tie, possible with four, is reported as uncertain).")

    if n_dom:
        st.warning(f"{n_dom} molecule(s) have a low-confidence prediction: they are tiny, unlike the "
                   "training compounds, or lack a typical antioxidant group (phenol OH, thiol, S/Se/Te, "
                   "...). See the 'Domain_note' column. Molecules outside the size range are reported "
                   "as 'Outside domain'.")

    # Single-molecule detail view
    if len(df) == 1 and bool(ok.iloc[0]):
        row = df.iloc[0]
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Consensus", row["Consensus"])
            st.metric("Mean probability", f"{row['Mean_probability']:.3f}")
            st.metric("Models voting antioxidant", f"{int(row['Votes_class1'])} / {len(used)}")
            mol = Chem.MolFromSmiles(row["Standardised_SMILES"])
            if mol is not None:
                st.image(Draw.MolToImage(mol, size=(320, 260)))
        with c2:
            st.bar_chart(pd.Series({m: row[f"{m}_prob"] for m in used}, name="Probability"),
                         y_label="Probability of antioxidant (class 1)")

    # Table
    sort = st.checkbox("Sort by mean probability (highest first)", value=False)
    prob_cols = [f"{m}_prob" for m in used]
    show_cols = (["ID", "Consensus", "Votes_class1", "Mean_probability"] + prob_cols
                 + ["Domain_note", "Status", "Standardised_SMILES"])
    view = df[show_cols]
    if sort:
        view = view.sort_values("Mean_probability", ascending=False, na_position="last")
    config = {
        "Votes_class1": st.column_config.NumberColumn("Votes (class 1)", format="%d"),
        "Mean_probability": st.column_config.ProgressColumn(
            "Mean probability", min_value=0.0, max_value=1.0, format="%.3f"),
    }
    for c in prob_cols:
        config[c] = st.column_config.NumberColumn(c.replace("_prob", ""), format="%.3f")
    st.dataframe(view, hide_index=True, width="stretch", column_config=config)

    st.download_button(
        "Download full results (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        file_name="antioxidant_predictions.csv",
        mime="text/csv",
    )

    # Structures
    valid = view[view["Status"] == "OK"].head(12)
    if len(valid) > 1:
        with st.expander(f"Structures of the first {len(valid)} valid molecules", expanded=False):
            mols, legends = [], []
            for _, r in valid.iterrows():
                m = Chem.MolFromSmiles(r["Standardised_SMILES"])
                if m is not None:
                    mols.append(m)
                    legends.append(f"{r['ID']}  (p={r['Mean_probability']:.2f})")
            if mols:
                st.image(Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(260, 220),
                                              legends=legends))

    bad = df[~ok][["ID", "Input_SMILES", "Status"]]
    if len(bad):
        with st.expander(f"{len(bad)} invalid input(s)", expanded=True):
            st.dataframe(bad, hide_index=True, width="stretch")

    with st.expander("How to read these predictions"):
        st.markdown(
            "- **Probability** is each model's sigmoid output for class 1 (IC50 < 50 µM).\n"
            "- **Votes** counts the models with probability ≥ 0.5; **consensus** is the "
            "majority.\n"
            "- The models favour phenolic radical-scavenging motifs; terpenoids, iridoids and "
            "sterols were mostly missed. Treat results as a screening aid to prioritise experiments."
        )
