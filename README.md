# Antioxidant GNN Predictor

A web server that predicts whether a compound is an antioxidant, using five graph neural networks
(GCN, GAT, GCL, AdaptGNN and TGCN) trained on ChEMBL IC50 data. It accompanies the manuscript

> [Authors] ([year]) [Title of the manuscript]. [Journal]. [DOI to be added]

**Web server:** [URL to be added] (hosted on the Streamlit Community Cloud)

## What it does

Enter SMILES strings or upload a file, and the server returns the probability that each compound is
an antioxidant from each selected model, together with the number of models that agree (votes), the
mean probability and a consensus call.

"Antioxidant" here means **IC50 < 50 µM** in the training assays (class 1). The models predict this
label, not antioxidant activity in general.

## How to use it

1. Open the **Predict** page.
2. Paste SMILES (one per line, with an optional name after the SMILES) or upload a CSV, TSV, TXT,
   SMI or XLSX file (up to 5,000 compounds per run).
3. Choose the models in the sidebar. GCN, TGCN and AdaptGNN are selected by default; GAT and GCL can
   be added. At least three models are always run.
4. Click **Predict**. The results table can be sorted and downloaded as a CSV file.

An example file is in `data/example_smiles.csv`.

## What happens to your input

1. **Standardisation.** The largest fragment is kept and charges are neutralised, as for the training
   data. Invalid SMILES, single atoms or ions without bonds, and structures with more than 300 atoms
   are rejected and reported, not silently dropped.
2. **Features.** A molecular graph is built with 20 atom features, 3 bond features and 7 molecular
   descriptors. Atom features and descriptors are normalised with the mean and standard deviation of
   the training set.
3. **Prediction.** Each model returns the probability of class 1. A probability of 0.5 or more is
   class 1. The trained weights are applied in a single forward pass (AdaptGNN is used without
   test-time adaptation).
4. **Output.** Per-model probability and class, number of class-1 votes, mean probability, consensus
   call, a note on applicability, the status and the standardised SMILES.

### Consensus calls

| Call | Meaning |
|---|---|
| Antioxidant | The majority of the models run predicted class 1 |
| Non-antioxidant | The majority predicted class 0 |
| Tie (uncertain) | The votes are equal (possible with four models) |
| Low confidence (no antioxidant group) | Antioxidant consensus, but the compound has no typical antioxidant group |
| Outside domain (unreliable) | The compound is much smaller or larger than the training compounds |
| Invalid input | The SMILES could not be processed |

### Applicability domain

* A compound is **outside the domain** if its number of heavy atoms or its molecular weight is outside
  the range of the training set (the lowest 1% and highest 1% of values are left out).
* A **note** is added if its Tanimoto similarity (Morgan fingerprints, radius 2, 2048 bits) to the most
  similar training compound is lower than that of 95% of the training compounds compared with their own
  most similar training compound.
* A **note** is also added if the compound has no typical antioxidant group (phenolic hydroxyl, thiol,
  aromatic amine, S, Se or Te atom, enol, hydroxylamine or hydrazine, or a long conjugated polyene).

## Limitations

* The hold-out AUCs were modest (0.655–0.672), so the probabilities rank compounds only moderately
  well. Use the output to prioritise compounds for experimental testing, not to replace it.
* The models favour phenolic radical-scavenging motifs. Terpenoids, iridoids and sterols were mostly
  missed.
* Some well-known antioxidants (for example Trolox, BHT and reduced glutathione) are labelled inactive
  in the training data, and carotenoids are not covered by it, so they can be predicted as
  non-antioxidants.
* The server gives no atom-level explanation. The Integrated Gradients and Myerson analyses are
  described in the manuscript.

## Run it on your own computer

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # the CPU build is enough
pip install -r requirements.txt
streamlit run Home.py
```

If `torch_geometric` fails to install, see
https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

To check the installation:

```bash
python tests/smoke_test.py           # pipeline with random weights
python tests/smoke_test.py --real    # the same checks with the trained weights in models/
```

## Repository layout

```
Home.py                 home page (workflow figure and text)
pages/1_Predict.py      prediction page
core/features.py        standardisation and the 20 atom / 3 bond / 7 molecular features
core/models.py          the five GNN architectures
core/predict.py         weight loading, batching, ensemble table, applicability checks
core/inputs.py          reading typed or uploaded SMILES
models/                 trained weights (*.pt), scaler.json, options.json, domain.json
assets/                 workflow figure
data/                   example input and reference antioxidants
tests/smoke_test.py     end-to-end check
tools/                  helper scripts (scaler, applicability domain, checks)
```

To change the default models, edit `BEST_MODELS` in `core/predict.py`.

## Citation

If you use this server, please cite the manuscript above.

## Licence

[Licence to be added, for example MIT]
