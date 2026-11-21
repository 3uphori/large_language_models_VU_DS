
import ast
import csv
import json
import re
from pathlib import Path

from dkfunc import load_questions, build_index, answer

# Load the same configuration as the main project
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

# Load DEV questions and chunks
questions = load_questions("eval/questions.jsonl", split="dev")

with open("data/processed/chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f if line.strip()]

index = build_index(chunks, CONFIG, cache_dir="data/processed")

# Output file and columns
output_path = Path("answers_dev_results.csv")

# True: discard the existing CSV and regenerate everything.
# False: resume, skipping (id, mode) pairs that are already saved.
OVERWRITE = False

if OVERWRITE:
    output_path.unlink(missing_ok=True)

fields = [
    "id", "mode", "category", "question",
    "gold_answer", "model_answer", "abstained",
    "citations", "unsupported_citations",
    "retrieved_articles", "latency_total_s",
    "prompt_tokens", "output_tokens",
]

# Resume: skip previously saved question/mode pairs
completed = set()

if output_path.exists():
    with output_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        reader = csv.DictReader(f)

        if reader.fieldnames != fields:
            raise ValueError(
                "Existing CSV columns do not match. "
                "Check answers_dev_results.csv before continuing."
            )

        completed = {
            (row["id"], row["mode"])
            for row in reader
        }

total = len(questions) * 3
print(f"Total: {total}; already completed: {len(completed)}")

# Generate and save each answer immediately
for mode in ["dense", "bm25", "hybrid"]:
    for q in questions:
        key = (q["id"], mode)

        if key in completed:
            continue

        print(
            f"[{len(completed) + 1}/{total}] "
            f"{mode.upper()} - {q['id']}",
            flush=True,
        )

        result = answer(
            index, q["question"], mode=mode, k=5
        )

        row = {
            "id": q["id"],
            "mode": mode,
            "category": q["category"],
            "question": q["question"],
            "gold_answer": q["gold_answer"],
            "model_answer": result["answer"],
            "abstained": result["abstained"],
            "citations": json.dumps(
                result["citations"], ensure_ascii=False
            ),
            "unsupported_citations": json.dumps(
                result["unsupported_citations"],
                ensure_ascii=False,
            ),
            "retrieved_articles": json.dumps(
                [hit["articles"] for hit in result["retrieved"]],
                ensure_ascii=False,
            ),
            "latency_total_s": result["latency_total_s"],
            "prompt_tokens": result["prompt_tokens"],
            "output_tokens": result["output_tokens"],
        }

        new_file = not output_path.exists()

        with output_path.open(
            "a", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)

            if new_file:
                writer.writeheader()

            writer.writerow(row)
            f.flush()

        completed.add(key)

print(f"\nCompleted: {len(completed)}/{total}")
print(f"Results saved to {output_path}")
