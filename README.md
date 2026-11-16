# Antioxidant GNN Predictor (Streamlit web server)

Web server for the manuscript's graph neural networks (GCN, GAT, GCL, AdaptGNN, TGCN)
trained to classify compounds as antioxidant (IC50 < 50 µM) or not.

* **Home** page: figure and text explaining how the prediction tool works.
* **Predict** page: paste SMILES or upload a CSV / TSV / TXT / SMI / XLSX file;
  get predictions from the three main models (**GCN, TGCN, AdaptGNN**, selected by default).
  GAT and GCL are optional extras you can tick in the sidebar (at least three models in total).
  Output: per-model probability and class, votes, mean probability and a majority-vote consensus. Unticked models are not run, so their scores
  cannot affect the result. To change the default models, edit `BEST_MODELS` in `core/predict.py`.
  Results can be downloaded as CSV.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build is enough
pip install -r requirements.txt
streamlit run Home.py
```

If `torch_geometric` fails to install, see
https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

## Before first use: add your trained weights

The project does not contain trained weights. Put `GCN.pt`, `GAT.pt`, `GCL.pt`,
`AdaptGNN.pt` and `TGCN.pt` in `models/` (the tool needs the three in `BEST_MODELS`: `GCN.pt`, `TGCN.pt`, `AdaptGNN.pt`), in the format described in
[`models/README.md`](models/README.md), including the training-set feature scaler.

If one of those three weight files is missing, the Predict page shows a warning and offers a
**Demo mode** (random weights) that only lets you test the interface; its output is
meaningless and is labelled as such on screen.

## Check the installation

```bash
python tests/smoke_test.py          # pipeline with random weights
python tests/smoke_test.py --real   # the same checks with the weights in models/
```

## Project layout

```
Home.py                    home page (workflow image + text)
pages/1_Predict.py         prediction page
core/features.py           standardisation + 20 atom / 3 bond / 7 molecular features
core/models.py             the five GNN architectures
core/predict.py            weight loading, batching, ensemble table
core/inputs.py             reading typed / uploaded SMILES
assets/workflow_overview.png  overview figure (regenerate: python tools/make_overview_figure.py)
models/                    put trained weights here
data/example_smiles.csv    example batch file
tests/smoke_test.py        end-to-end check
```

## Notes

* `data/reference_antioxidants.csv` lists established antioxidants (vitamin C and E, carotenoids,
  glutathione, Trolox, BHT). Molecules that match are labelled "Known antioxidant (literature)";
  the model's own probabilities are still shown. Add rows (name, smiles) to extend the list.

* Input SMILES are standardised as in the manuscript: largest fragment kept, charges
  neutralised. Single atoms / ions (no bonds) and structures over 300 atoms are rejected and
  listed as invalid. Up to 5,000 molecules per run.
* Class 1 (antioxidant) means probability ≥ 0.5, as in the study.
* The models favour phenolic motifs, so treat predictions as a way to prioritise compounds for
  experiments.
