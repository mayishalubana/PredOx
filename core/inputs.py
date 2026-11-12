"""Reading SMILES from typed text or uploaded files (pandas only, no torch)."""
from __future__ import annotations

import io
import re
from typing import List, Optional, Tuple

import pandas as pd

Entry = Tuple[str, str]  # (molecule id, smiles)

_SMILES_NAMES = {"smiles", "smile", "canonicalsmiles", "isomericsmiles", "cansmiles",
                 "structure", "molecule", "compoundsmiles", "cleansmiles"}


def parse_text_entries(text: str) -> List[Entry]:
    """One molecule per line: `SMILES` or `SMILES name` (space, tab or comma separated).

    Blank lines and lines starting with '#' are ignored; a header line starting
    with 'smiles' is skipped.
    """
    entries: List[Entry] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in re.split(r"[\s,;]+", line) if p]
        if not entries and parts[0].lower() in _SMILES_NAMES:
            continue  # header
        smiles = parts[0]
        name = " ".join(parts[1:]) if len(parts) > 1 else f"mol_{len(entries) + 1}"
        entries.append((name, smiles))
    return entries


def detect_smiles_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        key = re.sub(r"[^a-z]", "", str(col).lower())
        if key in _SMILES_NAMES:
            return col
    return None


def load_batch_file(raw: bytes, filename: str) -> pd.DataFrame:
    """Return a DataFrame from an uploaded CSV / TSV / TXT / SMI / XLSX file.

    Plain-text files (.txt, .smi) become a two-column table: ID, SMILES.
    """
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    text = raw.decode("utf-8-sig", errors="replace")
    if name.endswith((".csv", ".tsv")):
        return pd.read_csv(io.StringIO(text), sep=None, engine="python")
    entries = parse_text_entries(text)  # .txt / .smi / anything else
    return pd.DataFrame(entries, columns=["ID", "SMILES"])


def table_to_entries(df: pd.DataFrame, smiles_col, id_col=None) -> List[Entry]:
    entries: List[Entry] = []
    for i, row in df.iterrows():
        smi = "" if pd.isna(row[smiles_col]) else str(row[smiles_col]).strip()
        if id_col is None or pd.isna(row[id_col]):
            mol_id = f"row_{len(entries) + 1}"
        else:
            mol_id = str(row[id_col])
        entries.append((mol_id, smi))
    return entries
