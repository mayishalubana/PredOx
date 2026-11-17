# Antioxidant GNN Predictor

A web server that predicts whether a compound is an antioxidant, using five graph neural networks
(GCN, GAT, GCL, AdaptGNN and TGCN) trained on ChEMBL data. It goes with the manuscript:

> [Authors] ([year]) [Title of the manuscript]. [Journal]. [DOI to be added]

**Use it online:** [URL to be added]

## What it does

You enter SMILES strings or upload a file. For each compound the server shows:

* the probability of being an antioxidant from each model,
* how many models agree (votes) and the mean probability,
* a final call (consensus) and a note if the prediction may be unreliable.

"Antioxidant" means an IC50 below 50 µM in the training assays. The models predict this label, not
antioxidant activity in general.

## How to use it

1. Open the **Predict** page.
2. Paste SMILES (one per line, with an optional name after the SMILES) or upload a CSV, TSV, TXT, SMI or
   XLSX file (up to 5,000 compounds).
3. Choose the models in the sidebar. AdaptGNN, GAT and TGCN are selected by default. GCN and GCL can be
   added. At least three models are always run.
4. Click **Predict** and download the table as a CSV file if you wish.

An example file is in `data/example_smiles.csv`.

## How it works

1. **Clean the structure.** The largest fragment is kept and charges are neutralised. Invalid SMILES are
   reported, not dropped.
2. **Build the molecular graph** with 20 atom features, 3 bond features and 7 molecular descriptors.
3. **Predict.** Each model gives a probability. A value of 0.5 or more means antioxidant (class 1).
4. **Combine.** The votes, mean probability and consensus are calculated from the models you selected.

## What is in this repository

```
Home.py                 home page
pages/1_Predict.py      prediction page
core/                   structure cleaning, features, the five models, prediction
models/                 trained weights, feature scaling, settings, applicability domain
                        (see models/README.md)
data/                   example input and reference antioxidants
assets/                 workflow figure
tests/, tools/          checks and helper scripts
```

## Citation and licence

If you use this server, please cite the manuscript above.

Licence: [to be added, for example MIT]
