# Trained model weights go here

The app looks for one file per model, with exactly these names:

```
models/GCN.pt
models/GAT.pt
models/GCL.pt
models/AdaptGNN.pt
models/TGCN.pt
models/scaler.json      (only if the scaler is not stored inside each .pt file)
```

At least **three** of the five must be present. The app uses whichever are found.
These files are your own trained models; they are not included in this project.

## Checkpoint format

Save from your training code as a plain dictionary (tensors, numbers, lists only):

```python
import torch

torch.save(
    {
        "state_dict": model.state_dict(),
        "config": {"hidden": 128, "layers": 3, "heads": 4, "dropout": 0.2},
        "scaler": {                       # training-set statistics (lists of floats)
            "atom_mean": atom_mean.tolist(),   # 20 values
            "atom_std":  atom_std.tolist(),    # 20 values
            "mol_mean":  mol_mean.tolist(),    # 7 values
            "mol_std":   mol_std.tolist(),     # 7 values
        },
    },
    "models/GCN.pt",
)
```

* `config` must match the network you trained, because weights only load into a
  network of the same shape. If you leave it out, the defaults in
  `core/models.py` (`hidden=128, layers=3, heads=4, dropout=0.2`) are used.
* `scaler` holds the mean and standard deviation of the 20 atom features and the
  7 molecular descriptors computed on the **training set** (manuscript Section 2.3,
  z-score normalisation). Without it every input would be scaled differently from
  training and the probabilities would be wrong. Instead of storing it in each
  file you can write the same four lists once to `models/scaler.json`.
* The feature order is defined in `core/features.py`
  (`ATOM_FEATURE_NAMES`, `MOL_FEATURE_NAMES`). It must be the order used in training.

## If your training architectures differ

`core/models.py` contains reference implementations that follow the architectures
described in the manuscript (GCN, GAT, GCL, AdaptGNN, TGCN) around a shared
mean+max readout and an MLP head that receives the 7 molecular descriptors.
The manuscript does not give layer counts, widths or readout details, so your
trained networks may be laid out differently. Loading uses `strict=True`, so a
mismatch produces a clear error in the app ("Could not load GAT: ...") rather than
silent wrong results. In that case copy your own model classes into
`core/models.py` and make `build_model(name, config)` return them.

Not implemented: AdaptGNN's test-time adaptation step (updating the last
message-passing and normalisation layers on unlabeled test graphs). The app runs
plain inference with the trained weights. If your reported AdaptGNN numbers
used test-time adaptation, add that step in `core/predict.py`.
