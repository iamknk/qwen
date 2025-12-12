from __future__ import annotations
import json
from typing import Dict, List, Tuple

def _normalize(obj):
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return sorted((_normalize(x) for x in obj), key=lambda z: json.dumps(z, ensure_ascii=False))
    return obj

def _flatten_filters(foundFilters: List[dict]) -> List[Tuple[str, str]]:
    pairs = []
    for g in foundFilters or []:
        gk = g.get("key")
        for opt in g.get("options", []):
            ok = opt.get("key")
            if gk is not None and ok is not None:
                pairs.append((gk, ok))
    return pairs

def exact_match(y_true: dict, y_pred: dict) -> int:
    return int(_normalize(y_true) == _normalize(y_pred))

def prf1_on_pairs(true_pairs: List[Tuple[str,str]], pred_pairs: List[Tuple[str,str]]):
    tp = len(set(true_pairs) & set(pred_pairs))
    fp = len(set(pred_pairs) - set(true_pairs))
    fn = len(set(true_pairs) - set(pred_pairs))
    prec = tp / (tp + fp) if (tp+fp) else 0.0
    rec = tp / (tp + fn) if (tp+fn) else 0.0
    f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    return prec, rec, f1, tp, fp, fn

def jaccard(true_pairs, pred_pairs):
    A, B = set(true_pairs), set(pred_pairs)
    return len(A & B) / len(A | B) if (A|B) else 1.0

def schema_valid_rate(valid_flags: List[bool]) -> float:
    return sum(valid_flags) / len(valid_flags) if valid_flags else 0.0

def evaluate_records(records: List[dict]) -> Dict[str, float]:
    em, val_flags = [], []
    p_list, r_list, f_list, jac_list = [], [], [], []

    for rec in records:
        y = rec["gold"]
        yhat = rec["pred"]
        em.append(exact_match(y, yhat))
        tpairs = _flatten_filters(y.get("foundFilters", []))
        ppairs = _flatten_filters(yhat.get("foundFilters", []))
        p, r, f, *_ = prf1_on_pairs(tpairs, ppairs)
        p_list.append(p); r_list.append(r); f_list.append(f)
        jac_list.append(jaccard(tpairs, ppairs))
        val_flags.append(True)

    return {
        "exact_match": sum(em)/len(em) if em else 0.0,
        "macro_precision": sum(p_list)/len(p_list) if p_list else 0.0,
        "macro_recall": sum(r_list)/len(r_list) if r_list else 0.0,
        "macro_f1": sum(f_list)/len(f_list) if f_list else 0.0,
        "jaccard": sum(jac_list)/len(jac_list) if jac_list else 0.0,
        "valid_json_rate": sum(val_flags)/len(val_flags) if val_flags else 0.0,
    }
