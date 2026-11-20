from dkfunc import load_questions

import csv
import ast
import json
import re
from pathlib import Path
from dkfunc import build_index, retrieve

with open("project.ipynb", encoding="utf-8") as f:
    notebook = json.load(f)

setup = next(
    cell for cell in notebook["cells"]
    if cell.get("id") == "setup_config"
)

source = "".join(setup["source"])
match = re.search(r"(?ms)^CONFIG = (\{.*?^\})", source)
if match is None:
    raise ValueError("CONFIG nerastas project.ipynb")

CONFIG = ast.literal_eval(match.group(1))
print("Configuration loaded:", CONFIG["retrieval_mode"], CONFIG["top_k"])

questions = load_questions("eval/questions.jsonl", split="dev")

print(f"Loaded {len(questions)} DEV questions")

def retrieval_metrics(hits, gold_articles):
    """Calculate Hit@1, Hit@3, Hit@5 and MRR."""
    gold = set(gold_articles)

    ranks = [
        hit["rank"]
        for hit in hits
        if gold.intersection(hit["articles"])
    ]

    first_rank = min(ranks) if ranks else None

    return {
        "hit@1": int(first_rank is not None and first_rank <= 1),
        "hit@3": int(first_rank is not None and first_rank <= 3),
        "hit@5": int(first_rank is not None and first_rank <= 5),
        "mrr": 1 / first_rank if first_rank else 0.0,
    }

chunks_path = Path("data/processed/chunks.jsonl")

with chunks_path.open(encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f if line.strip()]

print(f"Loaded {len(chunks)} chunks")

index = build_index(chunks, CONFIG, cache_dir="data/processed")
print("Index ready")

rows = []

for mode in ["dense", "bm25", "hybrid"]:
    results = []

    for q in questions:
        if not q["gold_articles"]:
            continue

        hits = retrieve(index, q["question"], k=5, mode=mode)
        metrics = retrieval_metrics(hits, q["gold_articles"])
        results.append(metrics)

        rows.append({
            "id": q["id"],
            "mode": mode,
            "question": q["question"],
            "gold_articles": ",".join(q["gold_articles"]),
            "retrieved_articles": str([h["articles"] for h in hits]),
            **metrics,
        })

    print(f"\n{mode.upper()} ({len(results)} questions)")
    for metric in ["hit@1", "hit@3", "hit@5", "mrr"]:
        avg = sum(r[metric] for r in results) / len(results)
        print(f"{metric}: {avg:.3f}")

with open("retrieval_dev_results.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nResults saved to retrieval_dev_results.csv")