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
3. Choose the models in the sidebar. GCN, TGCN and AdaptGNN are selected by default. GAT and GCL can be
   added. At least three models are always run.
4. Click **Predict** and download the table as a CSV file if you wish.

An example file is in `data/example_smiles.csv`.

## How it works

1. **Clean the structure.** The largest fragment is kept and charges are neutralised. Invalid SMILES are
   reported, not dropped.
2. **Build the molecular graph** with 20 atom features, 3 bond features and 7 molecular descriptors.
3. **Predict.** Each model gives a probability. A value of 0.5 or more means antioxidant (class 1).
4. **Combine.** The votes, mean probability and consensus are calculated from the models you selected.

## What the consensus means

| Call | Meaning |
|---|---|
| Antioxidant | Most of the selected models predicted antioxidant |
| Non-antioxidant | Most of the selected models predicted non-antioxidant |
| Tie (uncertain) | The votes are equal (possible with four models) |
| Low confidence (no antioxidant group) | Antioxidant call, but the compound has no typical antioxidant group |
| Outside domain (unreliable) | The compound is much smaller or larger than the training compounds |
| Invalid input | The SMILES could not be processed |

A note in the `Domain_note` column is also added if the compound is not similar to any training compound
or has no typical antioxidant group (phenolic hydroxyl, thiol, aromatic amine, S, Se or Te atom, enol,
hydroxylamine or hydrazine, or a long conjugated polyene).

## Scope and limitations

**Scope.** The server is intended for screening and prioritising small organic compounds for experimental
testing of antioxidant activity. It predicts the training label (IC50 < 50 µM) for compounds with 11–54
heavy atoms and a molecular weight of 161.6–772.7, which is the range of the training set.

**Limitations.**

* Generalisation to new scaffolds is moderate (hold-out AUC 0.655–0.672). Use the output to choose
  compounds to test, not to replace testing.
* The models work best for phenolic compounds. Terpenoids, iridoids and sterols were mostly missed.
* Some well-known antioxidants (for example Trolox, BHT and glutathione) are labelled inactive in the
  training data, and carotenoids are not covered, so they can be predicted as non-antioxidants.
* The server does not show which atoms drive a prediction. That analysis is in the manuscript.

## Run it on your own computer

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run Home.py
```

If `torch_geometric` fails to install, see
https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

To check the installation, run `python tests/smoke_test.py --real`.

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
