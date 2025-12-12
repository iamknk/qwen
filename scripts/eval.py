#!/usr/bin/env python3
# scripts/eval_plus.py
#
# Robust cleaner + evaluator for zero/few/CoT model outputs.
# - Aggressive JSON extraction (FINAL JSON, code fences, first balanced object)
# - Wrapper unrolling and schema coercion
# - Ontology-aware sanitization (drops unknown groups/options; optional)
# - Ignores non-semantic fields (reason/found/option_key)
# - Computes EM, macro P/R/F1, Jaccard, Valid JSON rate
# - Emits per-run metrics.json, report.md, and a console summary
#
# Usage:
#   .venv/bin/python scripts/eval_plus.py \
#       --gold data/annotations.jsonl \
#       --zero predictions/qwen_zero_....jsonl \
#       --few  predictions/qwen_few_....jsonl \
#       --cot  predictions/qwen_cot_....jsonl
#
#   # auto-discover newest files by substring:
#   .venv/bin/python scripts/eval_plus.py \
#       --gold data/annotations.jsonl \
#       --auto_dir outputs/predictions \
#       --zero_glob zero --few_glob few --cot_glob cot
#
# Optional:
#   --ontology_dir data   # where ontology_filters.json / ontology_sorting.json live

from __future__ import annotations
import argparse
import json
import os
import re
from glob import glob
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Set

# ---------- optional pretty console ----------
def maybe_import_rich():
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.progress import track
        return Console(), Table, track
    except Exception:
        return None, None, None

console, RichTable, rich_track = maybe_import_rich()
def info(msg: str):  console.print(f"[bold cyan]›[/] {msg}") if console else print(f"› {msg}")
def warn(msg: str):  console.print(f"[bold yellow]![/] {msg}") if console else print(f"! {msg}")
def error(msg: str): console.print(f"[bold red]✖[/] {msg}") if console else print(f"✖ {msg}")
def progress_iter(it, desc): return rich_track(it, description=desc) if rich_track else it

# ---------- JSON extraction (robust) ----------
CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S|re.I)

def extract_first_json(s: str) -> Optional[str]:
    """
    Find the first valid JSON object in s. Handles:
      - whole string
      - <FINAL JSON>...</FINAL JSON>
      - ```json ... ```
      - first balanced {...} (string/escape-aware)
    Returns the JSON substring if valid; else None.
    """
    s = (s or "").strip()
    if not s:
        return None

    # 0) Whole string as-is
    try:
        json.loads(s)
        return s
    except Exception:
        pass

    # 1) <FINAL JSON>...</FINAL JSON>
    m = re.search(r"<FINAL JSON>(.*?)</FINAL JSON>", s, flags=re.S|re.I)
    if m:
        cand = m.group(1).strip()
        try:
            json.loads(cand)
            return cand
        except Exception:
            pass

    # 2) ```json ... ```
    m = CODE_FENCE_RE.search(s)
    if m:
        cand = m.group(1).strip()
        try:
            json.loads(cand)
            return cand
        except Exception:
            pass

    # 3) First balanced object scan (ignore braces in strings)
    n = len(s)
    i = 0
    while i < n:
        if s[i] == '{':
            depth = 0
            j = i
            in_str = False
            esc = False
            while j < n:
                ch = s[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == '\\':
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == '{':
                        depth += 1
                    elif ch == '}':
                        depth -= 1
                        if depth == 0:
                            cand = s[i:j+1]
                            try:
                                json.loads(cand)
                                return cand
                            except Exception:
                                break  # not valid; continue outer scan
                j += 1
        i += 1
    return None

# ---------- Ontology loading ----------
def load_ontology(ontology_dir: Optional[str]) -> Tuple[Dict[str, Set[str]], Set[str]]:
    """
    Returns:
      - group_to_options: { group_key -> set(option_keys) }
      - valid_sortings: set of sorting keys
    If files are missing, returns empty structures (sanitizer becomes permissive).
    """
    group_to_options: Dict[str, Set[str]] = {}
    valid_sortings: Set[str] = set()

    if not ontology_dir:
        return group_to_options, valid_sortings

    filters_path = Path(ontology_dir, "ontology_filters.json")
    sorting_path = Path(ontology_dir, "ontology_sorting.json")

    try:
        if filters_path.exists():
            with open(filters_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for g in data:
                gk = g.get("key")
                opts = {str(o.get("key")) for o in g.get("options", []) if isinstance(o, dict) and "key" in o}
                if gk:
                    group_to_options[str(gk)] = opts
    except Exception as e:
        warn(f"Could not read {filters_path}: {e}")

    try:
        if sorting_path.exists():
            with open(sorting_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for s in data:
                k = s.get("key")
                if k:
                    valid_sortings.add(str(k))
    except Exception as e:
        warn(f"Could not read {sorting_path}: {e}")

    return group_to_options, valid_sortings

# ---------- Schema coercion/sanitization ----------
EXPECTED_KEYS = {"foundFilters", "foundSorting", "minPrice", "maxPrice"}

WRAPPER_KEYS = ("response","result","output","data","answer","payload")

def unwrap(obj: Any) -> Any:
    # unwrap common wrappers recursively
    if isinstance(obj, dict):
        for k in WRAPPER_KEYS:
            if k in obj:
                return unwrap(obj[k])
        if "predicted" in obj:  # sometimes JSON is nested as a string here
            inner = obj["predicted"]
            if isinstance(inner, str):
                try: inner = json.loads(inner)
                except Exception: pass
            return unwrap(inner)
    return obj

def coerce_pred_schema(obj: Any) -> dict:
    """Bring arbitrary shapes to the target schema."""
    obj = unwrap(obj)

    # already in shape
    if isinstance(obj, dict) and (EXPECTED_KEYS & set(obj.keys())):
        return obj

    # bare list => assume foundFilters
    if isinstance(obj, list):
        return {"foundFilters": obj, "foundSorting": None, "minPrice": None, "maxPrice": None}

    # fallback empty
    return {"foundFilters": [], "foundSorting": None, "minPrice": None, "maxPrice": None}

def sanitize_pred(
    pred: dict,
    group_to_options: Dict[str, Set[str]],
    valid_sortings: Set[str],
    stats: Dict[str, int]
) -> dict:
    """
    - Drop unknown groups/options if ontology is provided.
    - Ignore extra fields (reason/found/option_key/whatever).
    - Coerce option entries to dicts with 'key'.
    """
    ff = pred.get("foundFilters", []) or []
    cleaned_filters: List[dict] = []

    for g in ff:
        if not isinstance(g, dict):
            # allow tuple/list pair like ("meals","breakfast")
            if isinstance(g, (list, tuple)) and len(g) == 2:
                gk, ok = str(g[0]), str(g[1])
                cleaned_filters.append({"key": gk, "options": [{"key": ok}]})
            else:
                stats["dropped_group_non_dict"] += 1
            continue

        gk = g.get("key")
        if gk is None:
            stats["dropped_group_missing_key"] += 1
            continue
        gk = str(gk)

        opts = g.get("options", [])
        norm_opts: List[dict] = []
        for o in opts:
            if isinstance(o, dict) and "key" in o:
                ok = str(o["key"])
            else:
                ok = str(o)  # accept string/number
            # ontology filter (if provided)
            if group_to_options:
                valid_opts = group_to_options.get(gk)
                if not valid_opts:
                    stats["dropped_group_unknown"] += 1
                    norm_opts = []
                    break
                if ok not in valid_opts:
                    stats["dropped_option_unknown"] += 1
                    continue
            norm_opts.append({"key": ok})

        if not norm_opts:
            continue

        cleaned_filters.append({"key": gk, "options": norm_opts})

    # sorting
    fs = pred.get("foundSorting")
    if isinstance(fs, str):
        fs = fs.strip() or None
    else:
        fs = None
    if fs and valid_sortings and fs not in valid_sortings:
        stats["dropped_sorting_unknown"] += 1
        fs = None

    # prices
    def norm_price(x):
        if x is None: return None
        try:
            # accept "123", 123.0, etc.
            return float(x)
        except Exception:
            return None

    out = {
        "foundFilters": cleaned_filters,
        "foundSorting": fs if fs else None,
        "minPrice": norm_price(pred.get("minPrice")),
        "maxPrice": norm_price(pred.get("maxPrice")),
    }
    return out

# ---------- Metrics ----------
def _normalize(obj):
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return sorted((_normalize(x) for x in obj), key=lambda z: json.dumps(z, ensure_ascii=False))
    return obj

def _flatten_filters(foundFilters: List[Any]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for g in (foundFilters or []):
        if isinstance(g, dict):
            gk = g.get("key")
            for o in g.get("options", []) or []:
                ok = o.get("key") if isinstance(o, dict) else str(o)
                if gk is not None and ok is not None:
                    pairs.append((str(gk), str(ok)))
        elif isinstance(g, (list, tuple)) and len(g) == 2:
            pairs.append((str(g[0]), str(g[1])))
    return pairs

def exact_match(y_true: dict, y_pred: dict) -> int:
    return int(_normalize(y_true) == _normalize(y_pred))

def prf1_on_pairs(true_pairs: List[Tuple[str,str]], pred_pairs: List[Tuple[str,str]]):
    A, B = set(true_pairs), set(pred_pairs)
    tp = len(A & B); fp = len(B - A); fn = len(A - B)
    prec = tp / (tp + fp) if (tp+fp) else 0.0
    rec  = tp / (tp + fn) if (tp+fn) else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    return prec, rec, f1

def jaccard(true_pairs, pred_pairs):
    A, B = set(true_pairs), set(pred_pairs)
    return len(A & B) / len(A | B) if (A|B) else 1.0

# ---------- I/O ----------
def load_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows

def load_gold(path: str) -> Dict[int, dict]:
    rows = load_jsonl(path)
    return {r["row_index"]: r for r in rows}

# ---------- Cleaner + Evaluator ----------
def clean_predictions(in_path: str, out_path: str) -> Tuple[int, int]:
    kept, total = 0, 0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(in_path, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                rec = json.loads(line)
            except Exception:
                continue

            raw = rec.get("predicted") or rec.get("model_output_raw") or ""
            cleaned = extract_first_json(raw)
            if cleaned is None:
                # nothing we can do
                continue
            try:
                json.loads(cleaned)
            except Exception:
                continue

            rec["predicted"] = cleaned
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    return kept, total

def evaluate(pred_path: str, gold_map: Dict[int, dict], ontology_dir: Optional[str]) -> dict:
    group_to_options, valid_sortings = load_ontology(ontology_dir)
    preds = load_jsonl(pred_path)

    records = []
    invalid = 0
    latencies: List[float] = []

    # sanitizer stats
    stats = {
        "dropped_group_non_dict": 0,
        "dropped_group_missing_key": 0,
        "dropped_group_unknown": 0,
        "dropped_option_unknown": 0,
        "dropped_sorting_unknown": 0,
    }

    for p in preds:
        ridx = p.get("row_index")
        gold_item = gold_map.get(ridx)
        if not gold_item:
            continue
        gold_json = gold_item.get("annotated")
        pred_txt = p.get("predicted")
        try:
            pred_json_raw = json.loads(pred_txt)
        except Exception:
            invalid += 1
            continue

        pred_json = coerce_pred_schema(pred_json_raw)
        pred_json = sanitize_pred(pred_json, group_to_options, valid_sortings, stats)

        if isinstance(p.get("latency_ms"), (int,float)):
            latencies.append(float(p["latency_ms"]))

        records.append({"gold": gold_json, "pred": pred_json})

    # Aggregate
    em, P, R, F1, J = [], [], [], [], []
    for rec in records:
        y, yhat = rec["gold"], rec["pred"]
        em.append(exact_match(y, yhat))
        tpairs = _flatten_filters(y.get("foundFilters", []))
        ppairs = _flatten_filters(yhat.get("foundFilters", []))
        p, r, f1 = prf1_on_pairs(tpairs, ppairs)
        P.append(p); R.append(r); F1.append(f1); J.append(jaccard(tpairs, ppairs))

    N = max(1, len(records))
    metrics = {
        "exact_match": sum(em)/N if records else 0.0,
        "macro_precision": sum(P)/N if records else 0.0,
        "macro_recall":    sum(R)/N if records else 0.0,
        "macro_f1":        sum(F1)/N if records else 0.0,
        "jaccard":         sum(J)/N if records else 0.0,
        "valid_json_rate": len(records) / (len(records)+invalid) if (records or invalid) else 0.0,
        "invalid_count":   invalid,
        "avg_latency_ms":  (sum(latencies)/len(latencies)) if latencies else None,
        "num_scored":      len(records),
        # sanitizer stats
        **stats,
    }
    return metrics

# ---------- Reports / Console ----------
def save_report(report_dir: str, metrics: dict):
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(report_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    # Markdown
    lines = ["# Evaluation Report\n"]
    for k, v in metrics.items():
        if isinstance(v, float):
            lines.append(f"- **{k}**: {v:.4f}")
        else:
            lines.append(f"- **{k}**: {v}")
    Path(report_dir, "report.md").write_text("\n".join(lines), encoding="utf-8")

def fmt4(x):
    if x is None: return "—"
    try: return f"{float(x):.4f}"
    except: return str(x)

def print_summary(rows: List[Tuple[str, dict, Tuple[int,int]]]):
    if RichTable and console:
        table = RichTable(title="Evaluation Summary")
        for col in ["run","EM","F1","P","R","Jaccard","ValidRate","Invalid","AvgLatency(ms)","Kept/Total","Scored","DropGrp?","DropOpt?"]:
            table.add_column(col, justify="right")
        for name, m, (kept,total) in rows:
            table.add_row(
                name,
                fmt4(m.get("exact_match")), fmt4(m.get("macro_f1")),
                fmt4(m.get("macro_precision")), fmt4(m.get("macro_recall")),
                fmt4(m.get("jaccard")), fmt4(m.get("valid_json_rate")),
                str(m.get("invalid_count")), fmt4(m.get("avg_latency_ms")),
                f"{kept}/{total}", str(m.get("num_scored")),
                str(m.get("dropped_group_unknown")), str(m.get("dropped_option_unknown")),
            )
        console.print(table)
    else:
        header = ["run","EM","F1","P","R","Jaccard","ValidRate","Invalid","AvgLatency(ms)","Kept/Total","Scored","DropGrp?","DropOpt?"]
        print("| " + " | ".join(header) + " |")
        print("|" + "|".join(["---"]*len(header)) + "|")
        for name, m, (kept,total) in rows:
            print("| {n} | {em} | {f1} | {p} | {r} | {j} | {v} | {ic} | {lat} | {kt} | {sc} | {dg} | {do} |".format(
                n=name, em=fmt4(m.get("exact_match")), f1=fmt4(m.get("macro_f1")),
                p=fmt4(m.get("macro_precision")), r=fmt4(m.get("macro_recall")),
                j=fmt4(m.get("jaccard")), v=fmt4(m.get("valid_json_rate")),
                ic=m.get("invalid_count"), lat=fmt4(m.get("avg_latency_ms")),
                kt=f"{kept}/{total}", sc=str(m.get("num_scored")),
                dg=str(m.get("dropped_group_unknown")), do=str(m.get("dropped_option_unknown"))
            ))

# ---------- Discovery ----------
def discover_file(dirpath: str, pattern: str) -> Optional[str]:
    cands = sorted([p for p in glob(os.path.join(dirpath, "*.jsonl")) if pattern in os.path.basename(p)])
    return cands[-1] if cands else None

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--zero")
    ap.add_argument("--few")
    ap.add_argument("--cot")
    ap.add_argument("--auto_dir")
    ap.add_argument("--zero_glob", default="zero")
    ap.add_argument("--few_glob",  default="few")
    ap.add_argument("--cot_glob",  default="cot")
    ap.add_argument("--reports_root",   default="outputs/reports")
    ap.add_argument("--pred_out_root",  default="outputs/predictions")
    ap.add_argument("--ontology_dir",   default="data", help="folder with ontology_filters.json & ontology_sorting.json (optional)")
    args = ap.parse_args()

    gold_map = load_gold(args.gold)
    info(f"Loaded gold annotations: {len(gold_map)} rows")

    files = {"zero": args.zero, "few": args.few, "cot": args.cot}
    if args.auto_dir:
        for k, patt in [("zero", args.zero_glob), ("few", args.few_glob), ("cot", args.cot_glob)]:
            if not files[k]:
                f = discover_file(args.auto_dir, patt)
                files[k] = f
                if f: info(f"Auto-discovered {k}: {f}")
                else: warn(f"No file found for {k} in {args.auto_dir} with pattern '{patt}'")

    rows_for_table: List[Tuple[str, dict, Tuple[int,int]]] = []
    for run_name in ["zero", "few", "cot"]:
        in_path = files.get(run_name)
        if not in_path:
            warn(f"Skipping {run_name}: no predictions file provided.")
            continue
        if not os.path.exists(in_path):
            error(f"Skipping {run_name}: file not found → {in_path}")
            continue

        cleaned_path = os.path.join(args.pred_out_root, f"{run_name}_clean.jsonl")
        info(f"[{run_name}] Cleaning → {cleaned_path}")
        kept, total = clean_predictions(in_path, cleaned_path)
        info(f"[{run_name}] Kept {kept}/{total} valid JSON predictions")

        info(f"[{run_name}] Evaluating…")
        metrics = evaluate(cleaned_path, gold_map, args.ontology_dir)
        report_dir = os.path.join(args.reports_root, run_name)
        save_report(report_dir, metrics)
        info(f"[{run_name}] Report written to {report_dir}/metrics.json and report.md")

        rows_for_table.append((run_name, metrics, (kept, total)))

    print("\n=== SUMMARY ===")
    print_summary(rows_for_table)

if __name__ == "__main__":
    main()
