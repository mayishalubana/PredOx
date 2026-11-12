"""Print what is inside the trained checkpoints in models/ (*.pt and *.pth).

Run from the folder that contains Home.py:

    python tools/inspect_checkpoints.py > ckpt_report.txt

The report lists layer names and shapes (no weight values), so it is safe to share.
It is used to match core/models.py to the networks that were actually trained.
"""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
paths = sorted(MODELS.glob("*.pt")) + sorted(MODELS.glob("*.pth"))


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True), "weights_only (plain tensors)"
    except Exception as first:  # noqa: BLE001
        try:
            obj = torch.load(path, map_location="cpu", weights_only=False)
            return obj, f"full pickle (weights_only failed: {type(first).__name__})"
        except Exception as second:  # noqa: BLE001
            return None, f"FAILED: {type(second).__name__}: {str(second)[:400]}"


def describe_state(sd, indent="    "):
    total = 0
    for k, v in sd.items():
        if hasattr(v, "shape"):
            total += v.numel()
            print(f"{indent}{k:65s} {tuple(v.shape)}")
        else:
            print(f"{indent}{k:65s} <{type(v).__name__}> {str(v)[:80]}")
    print(f"{indent}-> {total:,} elements in total")


def describe_extra(key, value):
    """Print non-weight entries (hyper-parameters, scaler, epoch ...) in short form."""
    if hasattr(value, "shape"):
        print(f"  {key}: tensor {tuple(value.shape)}")
    elif isinstance(value, dict):
        print(f"  {key}: dict with keys {list(value.keys())[:15]}")
    elif isinstance(value, (list, tuple)):
        print(f"  {key}: {type(value).__name__} of length {len(value)}; first items {str(value[:5])[:150]}")
    else:
        print(f"  {key}: {str(value)[:150]}")


if not paths:
    print(f"No .pt or .pth files found in {MODELS}")

for p in paths:
    print("=" * 90)
    print(f"{p.name}  ({p.stat().st_size / 1024:,.0f} KB)")
    obj, how = load(p)
    print("loaded as:", how)
    if obj is None:
        continue
    print("python type:", type(obj).__name__)

    if isinstance(obj, dict):
        print("top-level keys:", list(obj.keys())[:25])
        state_key = next((k for k in ("state_dict", "model_state_dict", "model", "net")
                          if k in obj and isinstance(obj[k], dict)), None)
        if state_key:
            print(f"weights found under '{state_key}':")
            describe_state(obj[state_key])
            print("other entries:")
            for k, v in obj.items():
                if k != state_key:
                    describe_extra(k, v)
        elif obj and all(hasattr(v, "shape") for v in obj.values()):
            print("plain state dict:")
            describe_state(obj)
        else:
            for k, v in obj.items():
                describe_extra(k, v)
    else:
        print("not a dict; it prints as:")
        print(obj)
