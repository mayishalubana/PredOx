# Trained models

The web server looks for one weight file per model in this folder, with exactly these names:

```
models/GCN.pth
models/GAT.pth
models/GCL.pth
models/AdaptGNN.pth
models/TGCN.pth
```

`.pt` files are also accepted. At least **three** of the five must be present, and the server uses whichever
are found. AdaptGNN, GAT and TGCN are the default models; GCN and GCL are optional.

Other files used by the server:

* `scaler.json`: mean and standard deviation of the 20 atom features and 7 molecular descriptors of the
  training set, used to scale every input (manuscript Section 2.3).
* `options.json`: network settings that are not stored in the weights (activation, normalisation, pooling,
  number of TGCN attention heads).
* `domain.json`: applicability-domain limits and the training SMILES, used to flag compounds that are
  unlike the training set.

## Checkpoint format

Each weight file is a plain PyTorch state dictionary (tensors only). The layer sizes are read from the
weights, so no separate configuration is needed. If a file does not fit the network in `core/models.py`,
the app shows a clear error ("Could not load GAT: ...") instead of giving wrong results.

The AdaptGNN file also contains the heads used for its self-supervised training; the server ignores them.
The test-time adaptation step of the original AdaptGNN method is **not** applied: the app runs plain
inference with the trained weights.
