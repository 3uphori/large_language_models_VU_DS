"""Hallucination test: off-topic questions (section 11).

None of these questions can be answered from the Labour Code, so the correct
behaviour is the fixed abstention text. Every question is answered in all three
retrieval modes with the same pipeline as evaluate_answers.py.

Output: offtopic_results.csv (resumes from rows already saved).
Usage:  python evaluate_offtopic.py
"""

import ast
import csv
import json
import re
from pathlib import Path

import dkfunc

QUESTIONS = Path("eval/offtopic_questions.jsonl")
OUTPUT = Path("offtopic_results.csv")
MODES = ["dense", "bm25", "hybrid"]


def load_config():
    """Read CONFIG from the setup cell of project.ipynb (same as the other evaluation scripts)."""
    notebook = json.loads(Path("project.ipynb").read_text(encoding="utf-8"))
    setup = next(c for c in notebook["cells"] if c.get("id") == "setup_config")
    match = re.search(r"(?ms)^CONFIG = (\{.*?^\})", "".join(setup["source"]))
    if match is None:
        raise ValueError("CONFIG not found in project.ipynb")
    return ast.literal_eval(match.group(1))


CONFIG = load_config()
questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
with open("data/processed/chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f if line.strip()]
index = dkfunc.build_index(chunks, CONFIG, cache_dir="data/processed")

fields = [
    "id", "kind", "mode", "question", "model_answer", "abstained", "abstained_only",
    "citations", "retrieved_articles", "latency_total_s", "prompt_tokens", "output_tokens",
]

completed = set()
if OUTPUT.exists():
    with OUTPUT.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise ValueError(f"Existing {OUTPUT} has different columns")
        completed = {(r["id"], r["mode"]) for r in reader}

total = len(questions) * len(MODES)
print(f"Total: {total}; already completed: {len(completed)}")
abstain = CONFIG["abstain_text"].rstrip(".")

for mode in MODES:
    for q in questions:
        if (q["id"], mode) in completed:
            continue
        print(f"[{len(completed) + 1}/{total}] {mode.upper()} - {q['id']}", flush=True)
        r = dkfunc.answer(index, q["question"], mode=mode, k=CONFIG["top_k"])
        row = {
            "id": q["id"],
            "kind": q["kind"],
            "mode": mode,
            "question": q["question"],
            "model_answer": r["answer"],
            "abstained": r["abstained"],
            # True only if the answer is the abstention text and nothing else
            "abstained_only": r["answer"].strip().rstrip(".") == abstain,
            "citations": json.dumps(r["citations"], ensure_ascii=False),
            "retrieved_articles": json.dumps([h["articles"] for h in r["retrieved"]], ensure_ascii=False),
            "latency_total_s": r["latency_total_s"],
            "prompt_tokens": r["prompt_tokens"],
            "output_tokens": r["output_tokens"],
        }
        new_file = not OUTPUT.exists()
        with OUTPUT.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        completed.add((q["id"], mode))

print(f"\nCompleted: {len(completed)}/{total}\nResults saved to {OUTPUT}")
