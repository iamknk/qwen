from pathlib import Path
import json

def load_master(master_path: str) -> str:
    return Path(master_path).read_text(encoding="utf-8").strip()

def load_few_shots(path: str):
    shots = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            shots.append(json.loads(line))
    return shots

def build_prompt(master: str, query_raw: str, mode: str, few_shots=None, cot_wrapper: str | None = None) -> str:
    if mode == "zero":
        return f"""SYSTEM INSTRUCTION:
{master}

Eingabe:
{query_raw}

Ausgabe: Nur das JSON-Objekt ausgeben — ohne Erklärungen.
""".strip()
    if mode == "few":
        few_txt = []
        for ex in (few_shots or [])[:8]:
            # Format each example as a German few-shot example
            inp = ex["input"].get("raw_query") or ex["input"].get("query_raw") or ""
            few_txt.append(
                "Beispiel Query:\n" + inp + "\nOutput:\n" + json.dumps(ex["output"], ensure_ascii=False)
            )
        few_block = "\n\n".join(few_txt)
        return f"""SYSTEM INSTRUCTION:
{master}

Beispiele

{few_block}

Eingabe:
{query_raw}

Ausgabe: Nur das JSON-Objekt; keine Erklärungen.
""".strip()
    if mode == "cot":
        cot = cot_wrapper or "Think step-by-step."
        return f"""SYSTEM INSTRUCTION:
{master}
{cot}

Eingabe:
{query_raw}

Ausgabe: Nur das finale JSON-Objekt.
""".strip()
    raise ValueError(f"Unknown mode: {mode}")
