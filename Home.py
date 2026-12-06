"""Home page: overview figure (study workflow + prediction tool), how it works.

Run with:  streamlit run Home.py
"""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="PredOx",
    page_icon="🧪",
    layout="wide",
)

st.title("PredOx")
st.subheader("Antioxidant activity prediction with graph neural networks")
st.markdown(
    "Enter SMILES, or upload a batch file, and get antioxidant predictions from an "
    "ensemble of graph neural networks. "
    "Predictions come by default from the three main models (**AdaptGNN, GAT and TGCN**); "
    "**GCN** and **GCL** can be added optionally. You get each model's probability, the mean "
    "probability and a consensus call."
)
st.page_link("pages/1_Predict.py", label="Open the prediction tool", icon="➡️")

st.divider()

# --------------------------------------------------------------------------- #
# Overview figure (study workflow + how the web tool predicts)
# --------------------------------------------------------------------------- #
st.header("How the prediction tool works")
st.image(
    str(ROOT / "assets" / "workflow_overview.png"),
    caption="Typed or uploaded SMILES are standardised, converted to graph features and scored by "
            "the selected models (AdaptGNN, GAT and TGCN by default; GCN and GCL optional).",
    width="stretch",
)

# --------------------------------------------------------------------------- #
# How the server works
# --------------------------------------------------------------------------- #
st.header("How this web server works")
st.markdown(
    """
1. **Input:** type or paste SMILES (one per line, optional name after the SMILES), or upload a
   CSV / TSV / TXT / SMI / XLSX file.
2. **Standardise:** the same cleaning as in training: largest fragment kept, charges neutralised.
   Invalid SMILES are reported, not silently dropped.
3. **Featurise:** 20 atom + 3 bond + 7 molecular features, scaled with the training-set statistics.
4. **Predict:** the main models (**AdaptGNN, GAT, TGCN**, selected by default; GCN and GCL optional, at least three in total) each return the probability of
   class 1 (antioxidant); a probability of **0.5 or more** counts as class 1, as in the study.
5. **Output:** per-model probability and class, number of class-1 votes, mean probability and a
   consensus (majority of the models run). Results can be downloaded as CSV.
"""
)

st.warning(
    "**Interpret predictions with care.** The models favour phenolic radical-scavenging motifs; "
    "terpenoids, iridoids and sterols were mostly missed. Use the output to prioritise compounds "
    "for experimental testing, not as a replacement for it."
)
st.info(
    "**What \"active\" means.** Active means IC50 < 50 µM in the training assays, so the models "
    "predict that cut-off, not antioxidant activity in general. Some well-known antioxidants are "
    "labelled inactive in the training data (for example Trolox, BHT and glutathione), and others "
    "such as carotenoids are not covered by it at all, so they can be predicted as non-antioxidant. "
    "Molecules that are tiny, unlike the training compounds, or that lack a typical antioxidant "
    "group are flagged as low confidence."
)

st.page_link("pages/1_Predict.py", label="Go to the prediction tool", icon="➡️")
