
import csv
from collections import defaultdict

input_file = "answers_dev_results.csv"
output_file = "answers_dev_scored.csv"

with open(input_file, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

# Automatic checks
for row in rows:
    row["abstained"] = row["abstained"].lower() == "true"

    row["has_citations"] = int(
        bool(row["citations"]) and row["citations"] != "[]"
    )

    row["citations_valid"] = int(
        row["unsupported_citations"] == "[]"
    )

    # Correctness and source support require separate evaluation
    row["correctness"] = ""
    row["source_support"] = ""

# Save results for further evaluation
fields = list(rows[0].keys())

with open(output_file, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

# Summary
results = defaultdict(list)

for row in rows:
    results[row["mode"]].append(row)

print("\nAUTOMATIC EVALUATION")

for mode, items in results.items():
    n = len(items)
    abstained = sum(r["abstained"] for r in items)
    cited = sum(r["has_citations"] for r in items)
    valid = sum(r["citations_valid"] for r in items)

    print(f"\n{mode.upper()} ({n} questions)")
    print(f"Abstained: {abstained}/{n}")
    print(f"Has citations: {cited}/{n}")
    print(f"No unsupported citation IDs: {valid}/{n}")

print(f"\nSaved to {output_file}")
