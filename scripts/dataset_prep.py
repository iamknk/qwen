from __future__ import annotations
import json
def load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows
def slice_split(rows: list, span: str) -> list:
    a, b = span.split(":")
    i = int(float(a) * len(rows))
    j = int(float(b) * len(rows))
    return rows[i:j]
def make_sft_pairs(rows: list) -> list:
    pairs = []
    for r in rows:
        q = r.get("query_raw") or r.get("raw_query")
        y = r.get("annotated")
        if q is None or y is None:
            continue
        pairs.append((q, y))
    return pairs
