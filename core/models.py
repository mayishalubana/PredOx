"""The five trained graph classifiers, rebuilt from the layer names and shapes
found in the trained checkpoints (GCN.pt, GAT.pt, GCL.pt, AdaptGNN.pt, TGCN.pt).

What the checkpoints fix (read from the weights, so it cannot be wrong):
  GAT       5 x GATv2Conv (7 heads x 115, bond features as edge_dim=3) + 5 norms,
            global_proj Linear(7,115), classifier Linear(805+115, 1)
  GCL       3 x GATv2Conv (5x69, 5x69, 1x69) + 2 norms, global_proj(7,69),
            classifier Linear(69+69, 1)
  AdaptGNN  3 x GATv2Conv (5x151, 5x151, 1x151) + 2 norms + adapter gamma/beta,
            global_proj(7,151), classifier Linear(151+151, 1)
            (decoder / edge-predictor heads are only used in pre-training and ignored)
  GCN       5 x GCNConv (20-134-134-134-134-1) with a learned edge weight
            Linear(3,1), 4 norms, global_term Linear(7,1) added to the graph score
  TGCN      Linear(20,123) embedding, 2 x GCNConv with learned edge weight, 2 transformer
            blocks (q/k/v 123->120, proj, 2 LayerNorms, feed-forward 123-246-123),
            global_proj(7,123), fc1 Linear(246,61), fc2 Linear(61,1)

What weights CANNOT reveal (activation functions, norm type, order of operations,
pooling type, number of attention heads, ...) are the *options* below. The defaults
are the most common choices; `tools/calibrate_models.py` tests all combinations
against known predictions and writes the matching ones to models/options.json.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GATv2Conv, GCNConv, global_add_pool, global_max_pool,
                                global_mean_pool)
from torch_geometric.nn import LayerNorm as PygLayerNorm
from torch_geometric.utils import to_dense_batch

from .features import ATOM_DIM, EDGE_DIM, MOL_DIM

MODEL_NAMES = ["GCN", "GAT", "GCL", "AdaptGNN", "TGCN"]
IGNORED_UNEXPECTED = ("feature_decoder.", "edge_predictor.")   # pre-training heads

# --------------------------------------------------------------------------- #
# Options (first value of each list = default)
# --------------------------------------------------------------------------- #
_COMMON = {
    "act": ["relu", "elu"],
    "norm": ["layer", "pyg_graph"],       # torch LayerNorm per node / PyG LayerNorm per graph
    "order": ["norm_act", "act_norm"],
    "residual": [True, False],
    "pool": ["mean", "add", "max"],
}
_GAT = {**_COMMON, "global_act": ["relu", "none"]}
_GCL = {**_GAT, "last_act": [False, True]}
SEARCH_SPACE: Dict[str, Dict[str, list]] = {
    "GAT": _GAT,
    "GCL": _GCL,
    "AdaptGNN": {**_GCL, "adapter": ["graph", "node", "none"], "adapter_form": ["mul", "film"]},
    "GCN": {**_COMMON, "ew_act": ["softplus", "sigmoid", "relu", "none"]},
    # exact architecture from tgcn_all_v3.py; only the number of heads is not stored in the weights
    "TGCN": {"heads": [4, 5, 6, 8]},
}
DEFAULT_OPTIONS = {n: {k: v[0] for k, v in space.items()} for n, space in SEARCH_SPACE.items()}

_ACT = {"relu": F.relu, "elu": F.elu, "gelu": F.gelu, "none": lambda x: x}
_POOL = {"mean": global_mean_pool, "add": global_add_pool, "max": global_max_pool}
_EW = {"sigmoid": torch.sigmoid, "softplus": F.softplus, "relu": F.relu, "none": lambda x: x}


def _norm_layer(kind, dim):
    return nn.LayerNorm(dim) if kind == "layer" else PygLayerNorm(dim)


def _apply_norm(norm, h, batch):
    return norm(h, batch) if isinstance(norm, PygLayerNorm) else norm(h)


def _count(sd, template):
    n = 0
    while template.format(n) in sd:
        n += 1
    return n


def _block(h_in, h, k, norms, opt, batch, last_act=False):
    """Post-convolution processing of layer k (norm + activation + optional residual)."""
    act = _ACT[opt["act"]]
    if k < len(norms):
        if opt["order"] == "norm_act":
            h = act(_apply_norm(norms[k], h, batch))
        else:
            h = _apply_norm(norms[k], act(h), batch)
    elif last_act:
        h = act(h)
    if opt["residual"] and h.shape == h_in.shape:
        h = h + h_in
    return h


class _Holder(nn.Module):
    pass


class _Adapter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, h, form):
        scale = self.gamma if form == "mul" else 1.0 + self.gamma
        return h * scale + self.beta


# --------------------------------------------------------------------------- #
# GAT / GCL / AdaptGNN : GATv2 stacks
# --------------------------------------------------------------------------- #
def _build_gatv2(sd, prefix, opt):
    convs, out_dims = [], []
    i = 0
    while f"{prefix}convs.{i}.lin_l.weight" in sd:
        w = sd[f"{prefix}convs.{i}.lin_l.weight"]
        att = sd[f"{prefix}convs.{i}.att"]
        bias = sd[f"{prefix}convs.{i}.bias"]
        heads, ch = int(att.shape[1]), int(att.shape[2])
        concat = bias.numel() == heads * ch
        convs.append(GATv2Conv(int(w.shape[1]), ch, heads=heads, concat=concat,
                               edge_dim=EDGE_DIM))
        out_dims.append(heads * ch if concat else ch)
        i += 1
    if not convs:
        raise ValueError(f"no '{prefix}convs.N.lin_l.weight' layers in the checkpoint")
    n_norms = _count(sd, prefix + "norms.{}.weight")
    norms = [_norm_layer(opt["norm"], out_dims[k]) for k in range(n_norms)]
    return nn.ModuleList(convs), nn.ModuleList(norms), out_dims[-1]


class GATv2Net(nn.Module):
    """GAT (prefix '') and GCL / AdaptGNN (prefix 'encoder.')."""

    def __init__(self, sd, opt, prefix=""):
        super().__init__()
        self.opt = opt
        convs, norms, d = _build_gatv2(sd, prefix, opt)
        if prefix:
            holder = _Holder()
            holder.convs, holder.norms = convs, norms
            setattr(self, prefix.rstrip("."), holder)
        else:
            self.convs, self.norms = convs, norms
        object.__setattr__(self, "_pieces", (convs, norms))   # unregistered alias
        gdim = int(sd["global_proj.weight"].shape[0])
        self.adapter = _Adapter(d) if "adapter.gamma" in sd else None
        self.global_proj = nn.Linear(MOL_DIM, gdim)
        self.classifier = nn.Linear(d + gdim, 1)

    def forward(self, data):
        convs, norms = self._pieces
        opt = self.opt
        h = data.x
        for k, conv in enumerate(convs):
            out = conv(h, data.edge_index, data.edge_attr)
            h = _block(h, out, k, norms, opt, data.batch, opt.get("last_act", False))
        mode = opt.get("adapter", "none") if self.adapter is not None else "none"
        form = opt.get("adapter_form", "mul")
        if mode == "node":
            h = self.adapter(h, form)
        g = _POOL[opt["pool"]](h, data.batch)
        if mode == "graph":
            g = self.adapter(g, form)
        m = _ACT[opt["global_act"]](self.global_proj(data.mol_feat))
        return self.classifier(torch.cat([g, m], dim=1)).squeeze(-1)


# --------------------------------------------------------------------------- #
# GCN
# --------------------------------------------------------------------------- #
class GCNNet(nn.Module):
    def __init__(self, sd, opt):
        super().__init__()
        self.opt = opt
        self.edge_weight_proj = nn.Linear(EDGE_DIM, 1)
        convs, dims = [], []
        i = 0
        while f"convs.{i}.lin.weight" in sd:
            w = sd[f"convs.{i}.lin.weight"]
            convs.append(GCNConv(int(w.shape[1]), int(w.shape[0])))
            dims.append(int(w.shape[0]))
            i += 1
        self.convs = nn.ModuleList(convs)
        n_norms = _count(sd, "norms.{}.weight")
        self.norms = nn.ModuleList([_norm_layer(opt["norm"], dims[k]) for k in range(n_norms)])
        self.global_term = nn.Linear(MOL_DIM, 1)

    def forward(self, data):
        opt = self.opt
        ew = _EW[opt["ew_act"]](self.edge_weight_proj(data.edge_attr)).squeeze(-1)
        h = data.x
        for k, conv in enumerate(self.convs):
            out = conv(h, data.edge_index, ew)
            h = _block(h, out, k, self.norms, opt, data.batch)
        graph_score = _POOL[opt["pool"]](h, data.batch).squeeze(-1)
        return graph_score + self.global_term(data.mol_feat).squeeze(-1)


# --------------------------------------------------------------------------- #
# TGCN
# --------------------------------------------------------------------------- #
class _MHAttention(nn.Module):
    def __init__(self, dim, inner, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim, inner)
        self.key = nn.Linear(dim, inner)
        self.value = nn.Linear(dim, inner)
        self.proj = nn.Linear(inner, dim)

    def forward(self, x, key_mask):
        B, N, _ = x.shape
        H = self.heads
        dh = self.query.out_features // H

        def split(t):
            return t.view(B, N, H, dh).transpose(1, 2)           # (B, H, N, dh)

        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        scores = q @ k.transpose(-1, -2) / math.sqrt(dh)         # (B, H, N, N)
        scores = scores.masked_fill(~key_mask[:, None, None, :], float("-inf"))  # ignore padding
        w = torch.softmax(scores, dim=-1)
        out = (w @ v).transpose(1, 2).reshape(B, N, H * dh)
        return self.proj(out)


class _TBlock(nn.Module):
    """Post-norm transformer block with GELU feed-forward (as in tgcn_all_v3.py)."""

    def __init__(self, dim, inner, ffdim, heads):
        super().__init__()
        self.attention = _MHAttention(dim, inner, heads)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ffdim), nn.GELU(), nn.Dropout(0.0),
                                nn.Linear(ffdim, dim), nn.Dropout(0.0))

    def forward(self, x, key_mask):
        x = self.norm1(x + self.attention(x, key_mask))
        return self.norm2(x + self.ff(x))


class TGCNNet(nn.Module):
    """embedding -> [GCNConv + ReLU (+ residual of previous conv output) -> transformer] x L
    -> mean pool -> concat relu(global_proj) -> fc1 -> ReLU -> fc2."""

    def __init__(self, sd, opt):
        super().__init__()
        self.opt = opt
        d = int(sd["embedding.weight"].shape[0])
        self.embedding = nn.Linear(int(sd["embedding.weight"].shape[1]), d)
        self.edge_weight_proj = nn.Linear(EDGE_DIM, 1)
        n_conv = _count(sd, "convs.{}.lin.weight")
        self.convs = nn.ModuleList([GCNConv(d, d) for _ in range(n_conv)])
        n_tr = _count(sd, "transformers.{}.attention.query.weight")
        inner = int(sd["transformers.0.attention.query.weight"].shape[0])
        ffdim = int(sd["transformers.0.ff.0.weight"].shape[0])
        heads = int(opt["heads"])
        if inner % heads:
            raise ValueError(f"heads={heads} does not divide the attention width {inner}")
        self.transformers = nn.ModuleList(
            [_TBlock(d, inner, ffdim, heads) for _ in range(n_tr)])
        self.global_proj = nn.Linear(MOL_DIM, d)
        self.fc1 = nn.Linear(int(sd["fc1.weight"].shape[1]), int(sd["fc1.weight"].shape[0]))
        self.fc2 = nn.Linear(int(sd["fc2.weight"].shape[1]), 1)

    def forward(self, data):
        ew = F.softplus(self.edge_weight_proj(data.edge_attr)).squeeze(-1)
        h = self.embedding(data.x)                                # no activation after embedding
        prev = None
        for conv, tr in zip(self.convs, self.transformers):
            xc = F.relu(conv(h, data.edge_index, ew))
            if prev is not None and prev.shape == xc.shape:
                xc = xc + prev                                    # residual across GCN layers
            prev = xc
            dense, mask = to_dense_batch(xc, data.batch)
            h = tr(dense, mask)[mask]
        g = global_mean_pool(h, data.batch)
        m = F.relu(self.global_proj(data.mol_feat))
        z = F.relu(self.fc1(torch.cat([g, m], dim=1)))
        return self.fc2(z).squeeze(-1)


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #
def build_model(name: str, state_dict: dict, options: Optional[dict] = None) -> nn.Module:
    """Build `name` with the layer sizes found in `state_dict`, load it strictly.

    Raises RuntimeError listing missing / unexpected keys if the weights do not fit.
    """
    if name not in SEARCH_SPACE:
        raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
    opt = {**DEFAULT_OPTIONS[name], **(options or {})}
    for key, value in opt.items():
        if key not in SEARCH_SPACE[name]:
            raise ValueError(f"{name}: unknown option '{key}'")
        if value not in SEARCH_SPACE[name][key]:
            raise ValueError(f"{name}: option {key}={value!r} not in {SEARCH_SPACE[name][key]}")

    if name == "GAT":
        model = GATv2Net(state_dict, opt, prefix="")
    elif name in ("GCL", "AdaptGNN"):
        model = GATv2Net(state_dict, opt, prefix="encoder.")
    elif name == "GCN":
        model = GCNNet(state_dict, opt)
    else:
        model = TGCNNet(state_dict, opt)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    unexpected = [k for k in unexpected if not k.startswith(IGNORED_UNEXPECTED)]
    if missing or unexpected:
        raise RuntimeError(
            f"{name}: weights do not fit the network. Missing keys: {missing[:6]}; "
            f"unexpected keys: {unexpected[:6]}")
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Reference shapes (= the layout of the trained checkpoints) for demo / tests
# --------------------------------------------------------------------------- #
def _gatv2_shapes(prefix, in_dim, layers, n_norms):
    shapes, d = {}, in_dim
    for i, (h, c, concat) in enumerate(layers):
        p, out = f"{prefix}convs.{i}.", (h * c if concat else c)
        shapes[p + "att"] = (1, h, c)
        shapes[p + "bias"] = (out,)
        shapes[p + "lin_l.weight"] = (h * c, d)
        shapes[p + "lin_l.bias"] = (h * c,)
        shapes[p + "lin_r.weight"] = (h * c, d)
        shapes[p + "lin_r.bias"] = (h * c,)
        shapes[p + "lin_edge.weight"] = (h * c, EDGE_DIM)
        if i < n_norms:
            shapes[f"{prefix}norms.{i}.weight"] = (out,)
            shapes[f"{prefix}norms.{i}.bias"] = (out,)
        d = out
    return shapes, d


def reference_shapes(name: str) -> Dict[str, tuple]:
    if name == "GAT":
        s, d = _gatv2_shapes("", ATOM_DIM, [(7, 115, True)] * 5, 5)
        s.update({"global_proj.weight": (115, MOL_DIM), "global_proj.bias": (115,),
                  "classifier.weight": (1, d + 115), "classifier.bias": (1,)})
        return s
    if name in ("GCL", "AdaptGNN"):
        c = 69 if name == "GCL" else 151
        s, d = _gatv2_shapes("encoder.", ATOM_DIM, [(5, c, True), (5, c, True), (1, c, False)], 2)
        s.update({"global_proj.weight": (c, MOL_DIM), "global_proj.bias": (c,),
                  "classifier.weight": (1, d + c), "classifier.bias": (1,)})
        if name == "AdaptGNN":
            s.update({"adapter.gamma": (c,), "adapter.beta": (c,),
                      "feature_decoder.net.0.weight": (c, c), "feature_decoder.net.0.bias": (c,),
                      "feature_decoder.net.2.weight": (ATOM_DIM, c),
                      "feature_decoder.net.2.bias": (ATOM_DIM,),
                      "edge_predictor.net.0.weight": (c, 2 * c),
                      "edge_predictor.net.0.bias": (c,),
                      "edge_predictor.net.2.weight": (1, c), "edge_predictor.net.2.bias": (1,)})
        return s
    if name == "GCN":
        dims = [(134, ATOM_DIM), (134, 134), (134, 134), (134, 134), (1, 134)]
        s = {"edge_weight_proj.weight": (1, EDGE_DIM), "edge_weight_proj.bias": (1,)}
        for i, (o, n) in enumerate(dims):
            s[f"convs.{i}.bias"] = (o,)
            s[f"convs.{i}.lin.weight"] = (o, n)
        for i in range(4):
            s[f"norms.{i}.weight"] = (134,)
            s[f"norms.{i}.bias"] = (134,)
        s.update({"global_term.weight": (1, MOL_DIM), "global_term.bias": (1,)})
        return s
    if name == "TGCN":
        d, inner, ff = 123, 120, 246
        s = {"embedding.weight": (d, ATOM_DIM), "embedding.bias": (d,),
             "edge_weight_proj.weight": (1, EDGE_DIM), "edge_weight_proj.bias": (1,)}
        for i in range(2):
            s[f"convs.{i}.bias"] = (d,)
            s[f"convs.{i}.lin.weight"] = (d, d)
        for i in range(2):
            p = f"transformers.{i}."
            for q in ("query", "key", "value"):
                s[f"{p}attention.{q}.weight"] = (inner, d)
                s[f"{p}attention.{q}.bias"] = (inner,)
            s[p + "attention.proj.weight"] = (d, inner)
            s[p + "attention.proj.bias"] = (d,)
            for n in ("norm1", "norm2"):
                s[f"{p}{n}.weight"] = (d,)
                s[f"{p}{n}.bias"] = (d,)
            s[p + "ff.0.weight"], s[p + "ff.0.bias"] = (ff, d), (ff,)
            s[p + "ff.3.weight"], s[p + "ff.3.bias"] = (d, ff), (d,)
        s.update({"global_proj.weight": (d, MOL_DIM), "global_proj.bias": (d,),
                  "fc1.weight": (61, 2 * d), "fc1.bias": (61,),
                  "fc2.weight": (1, 61), "fc2.bias": (1,)})
        return s
    raise ValueError(name)


def reference_state_dict(name: str, seed: int = 0) -> dict:
    """Random weights with exactly the shapes of the trained checkpoints.
    Used only for demo mode and tests; outputs are meaningless."""
    g = torch.Generator().manual_seed(seed + sum(map(ord, name)))
    return {k: torch.randn(*shape, generator=g) * 0.1
            for k, shape in reference_shapes(name).items()}
