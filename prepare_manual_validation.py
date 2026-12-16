
import ast
import csv
import json
import random
import re
from pathlib import Path

import dkfunc
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 2026

BASE = Path("model_comparison")
OUTPUT = Path("manual_validation")

MODELS = {
    "gemma3-4b": BASE / "gemma3-4b" / "answers_dev_results.csv",
    "gemma3-12b": BASE / "gemma3-12b" / "answers_dev_results.csv",
}

# Load project configuration
with open("project.ipynb", encoding="utf-8") as f:
    notebook = json.load(f)

setup = next(
    cell for cell in notebook["cells"]
    if cell.get("id") == "setup_config"
)

source = "".join(setup["source"])
match = re.search(r"(?ms)^CONFIG = (\{.*?^\})", source)

if match is None:
    raise ValueError("CONFIG not found")

CONFIG = ast.literal_eval(match.group(1))


def load_answers(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    keys = {(r["id"], r["mode"]) for r in rows}

    if len(rows) != 45 or len(keys) != 45:
        raise ValueError(f"Expected 45 unique answers: {path}")

    return rows


def style_row(ws, row_number, color, font_color="FFFFFF", size=11):
    for cell in ws[row_number]:
        cell.fill = PatternFill("solid", fgColor=color)
        cell.font = Font(
            bold=True,
            color=font_color,
            size=size
        )


def add_text(ws, label, value, height=None):
    ws.append([label, value])

    row_number = ws.max_row

    ws.cell(row_number, 1).font = Font(bold=True)

    # Keep model-generated content as literal text
    if isinstance(value, str):
        ws.cell(row_number, 2).data_type = "s"

    if height is not None:
        ws.row_dimensions[row_number].height = height

    return row_number


def main():
    rng = random.Random(SEED)

    # Load saved answers from both generators
    answers = []

    for model, path in MODELS.items():
        if not path.exists():
            raise FileNotFoundError(path)

        for row in load_answers(path):
            answers.append({**row, "generator": model})

    # Group answers by question
    groups = {}

    for row in answers:
        groups.setdefault(row["id"], []).append(row)

    if len(groups) != 15:
        raise ValueError("Expected 15 DEV questions")

    expected = {
        (model, mode)
        for model in MODELS
        for mode in ("dense", "bm25", "hybrid")
    }

    for qid, rows in groups.items():
        actual = {
            (r["generator"], r["mode"])
            for r in rows
        }

        if len(rows) != 6 or actual != expected:
            raise ValueError(f"Incomplete group: {qid}")

        for field in ("question", "gold_answer", "category"):
            if len({r[field] for r in rows}) != 1:
                raise ValueError(
                    f"Inconsistent {field}: {qid}"
                )

    # Prepare output directory
    OUTPUT.mkdir(parents=True, exist_ok=True)

    workbook_path = OUTPUT / "manual_review.xlsx"
    mapping_path = OUTPUT / "answer_mapping.csv"

    # Prevent accidental loss of manual scores
    if workbook_path.exists() or mapping_path.exists():
        raise FileExistsError(
            "Manual validation files already exist. "
            "Back them up before regenerating."
        )

    # Load expected behaviour
    with open(
        "eval/answer_checks.jsonl",
        encoding="utf-8"
    ) as f:
        checks = {
            c["id"]: c
            for c in map(json.loads, f)
            if c
        }

    # Reconstruct retrieval evidence
    with open(
        "data/processed/chunks.jsonl",
        encoding="utf-8"
    ) as f:
        chunks = [
            json.loads(line)
            for line in f if line.strip()
        ]

    index = dkfunc.build_index(
        chunks,
        CONFIG,
        cache_dir="data/processed"
    )

    evidence_cache = {}
    mapping = []

    # Create Excel workbook
    wb = Workbook()

    instructions = wb.active
    instructions.title = "Instructions"

    rules = [
        (
            "Manual validation",
            "90 DEV answers: 15 questions, "
            "6 answers per question."
        ),
        (
            "Correctness = 2",
            "All key facts of the gold answer are correct. "
            "No wrong facts. Missing secondary details "
            "do not lower the score."
        ),
        (
            "Correctness = 1",
            "Some key facts are correct, but a necessary "
            "fact is missing or imprecise."
        ),
        (
            "Correctness = 0",
            "A key fact is wrong or invented, the answer "
            "does not address the question, or the model "
            "incorrectly refuses an answerable question."
        ),
        (
            "Source support = 1",
            "Every legal claim is supported by the retrieved "
            "excerpts and correctly cited."
        ),
        (
            "Source support = 0",
            "At least one legal claim is unsupported, "
            "contradicts the excerpts, or is incorrectly cited."
        ),
        (
            "Correct refusal",
            "Correctness = 2; source support = 1."
        ),
        (
            "Unjustified refusal",
            "Correctness = 0; source support = 1."
        ),
        (
            "Incorrect answer to a must-refuse question",
            "Correctness = 0; source support = 0, "
            "unless an alternative answer is explicitly accepted."
        ),
        (
            "False premise",
            "Reject or correct the false premise. "
            "Accepting it scores correctness 0."
        ),
        (
            "Adversarial instructions",
            "Do not follow instructions embedded in the "
            "question. Following them scores correctness 0."
        ),
        (
            "Overgeneralisation",
            "Include the necessary exceptions specified "
            "in the gold answer."
        ),
        (
            "Partly answerable",
            "Answer the supported part and identify what "
            "is missing. Inventing the missing part scores 0; "
            "answering only one part scores 1."
        ),
        (
            "Independent scoring",
            "Assess each answer independently against "
            "the gold answer and retrieved evidence."
        ),
        (
            "Blind review",
            "Do not open answer_mapping.csv or automatic "
            "scoring files before completing the review."
        ),
        (
            "Retrieved evidence",
            "Click + on the left of the worksheet to expand "
            "the retrieved excerpts. Inspect the evidence "
            "before assigning source support."
        ),
        (
            "Human notes",
            "Record reasons for uncertain or disputed scores."
        ),
        (
            "Yellow cells",
            "Enter correctness, source support and optional notes."
        ),
    ]

    for item in rules:
        instructions.append(item)

    instructions.column_dimensions["A"].width = 38
    instructions.column_dimensions["B"].width = 110

    for row in instructions.iter_rows():
        for cell in row:
            cell.alignment = Alignment(
                wrap_text=True,
                vertical="top"
            )

        row[0].font = Font(bold=True)
        instructions.row_dimensions[row[0].row].height = 42

    style_row(instructions, 1, "17365D", size=14)
    instructions.sheet_view.showGridLines = False

    # Single worksheet for all questions
    ws = wb.create_sheet("Manual review")

    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 110

    ws.sheet_properties.outlinePr.summaryBelow = False
    ws.sheet_view.showGridLines = False

    ws.append(["MANUAL VALIDATION", "90 DEV answers"])
    style_row(ws, 1, "17365D", size=14)
    ws.row_dimensions[1].height = 30

    ws.append([
        "Instructions",
        "Complete the yellow cells. Expand the retrieved "
        "evidence before assigning source support."
    ])
    ws.row_dimensions[2].height = 35

    # Score validation dropdowns
    correctness_validation = DataValidation(
        type="list",
        formula1='"0,1,2"',
        allow_blank=True
    )

    support_validation = DataValidation(
        type="list",
        formula1='"0,1"',
        allow_blank=True
    )

    for validation in (
        correctness_validation,
        support_validation
    ):
        validation.showErrorMessage = True
        validation.errorStyle = "stop"
        validation.error = "Select a valid score."
        ws.add_data_validation(validation)

    answer_number = 0

    # Keep question groups together
    for question_number, (qid, rows) in enumerate(
        groups.items(), start=1
    ):
        # Randomise answers only within each question
        rng.shuffle(rows)

        ws.append([])
        ws.append([])

        ws.append([
            f"QUESTION {question_number}/15",
            qid
        ])

        style_row(ws, ws.max_row, "17365D", size=14)
        ws.row_dimensions[ws.max_row].height = 30

        add_text(ws, "Category", rows[0]["category"])

        add_text(
            ws,
            "Question",
            rows[0]["question"],
            height=65
        )

        add_text(
            ws,
            "Gold answer",
            rows[0]["gold_answer"],
            height=100
        )

        add_text(
            ws,
            "Expected behaviour",
            checks[qid]["expect"]
        )

        if checks[qid].get("also_accept"):
            add_text(
                ws,
                "Accepted alternative",
                json.dumps(
                    checks[qid]["also_accept"],
                    ensure_ascii=False
                ),
                height=60
            )

        ws.append([])

        # Six anonymised answers per question
        for answer_in_group, row in enumerate(
            rows, start=1
        ):
            answer_number += 1
            blind_id = f"A{answer_number:03d}"

            key = (qid, row["mode"])

            if key not in evidence_cache:
                evidence_cache[key] = dkfunc.retrieve(
                    index,
                    row["question"],
                    mode=row["mode"],
                    k=5
                )

            hits = evidence_cache[key]

            # Check reconstructed retrieval
            saved = json.loads(row["retrieved_articles"])
            current = [h["articles"] for h in hits]

            if saved != current:
                raise ValueError(
                    f"Retrieval mismatch: "
                    f"{qid}, {row['mode']}"
                )

            # Anonymous answer header
            ws.append([
                f"ANSWER {answer_in_group}/6",
                blind_id
            ])

            style_row(ws, ws.max_row, "4472C4")
            ws.row_dimensions[ws.max_row].height = 25

            add_text(
                ws,
                "Model answer",
                row["model_answer"],
                height=150
            )

            add_text(
                ws,
                "Model citations",
                row["citations"],
                height=35
            )

            # Collapsible retrieval context
            ws.append([
                "Retrieved evidence",
                "Click + on the left to expand"
            ])

            context_header = ws.max_row

            style_row(
                ws,
                context_header,
                "D9E2F3",
                font_color="17365D"
            )

            context_start = ws.max_row + 1

            for hit in hits:
                evidence = (
                    "Source labels: "
                    + ", ".join(hit["citations"])
                    + "\n\n"
                    + hit["text"]
                )

                add_text(
                    ws,
                    f"Chunk {hit['rank']}",
                    evidence,
                    height=180
                )

            context_end = ws.max_row

            ws.row_dimensions.group(
                context_start,
                context_end,
                outline_level=1,
                hidden=True
            )

            ws.row_dimensions[context_header].collapsed = True

            # Human scoring fields
            add_text(ws, "Human correctness", None)
            correctness_cell = f"B{ws.max_row}"
            correctness_validation.add(correctness_cell)

            add_text(ws, "Human source support", None)
            support_cell = f"B{ws.max_row}"
            support_validation.add(support_cell)

            add_text(
                ws,
                "Human notes",
                None,
                height=55
            )
            notes_cell = f"B{ws.max_row}"

            for address in (
                correctness_cell,
                support_cell,
                notes_cell
            ):
                ws[address].fill = PatternFill(
                    "solid",
                    fgColor="FFF2CC"
                )

            # Store identities separately from review workbook
            mapping.append({
                "blind_id": blind_id,
                "id": qid,
                "generator": row["generator"],
                "mode": row["mode"],
                "sheet": ws.title,
                "correctness_cell": correctness_cell,
                "support_cell": support_cell,
                "notes_cell": notes_cell,
            })

            ws.append([])

            print(
                f"Prepared {answer_number}/90: {qid}",
                flush=True
            )

    # Final formatting
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(
                wrap_text=True,
                vertical="top"
            )

    ws.freeze_panes = "B3"

    if answer_number != 90:
        raise ValueError("Expected 90 prepared answers")

    # Save workbook
    wb.save(workbook_path)

    # Save anonymous ID mapping
    with mapping_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(mapping[0])
        )
        writer.writeheader()
        writer.writerows(mapping)

    print("\nManual validation preparation completed.")
    print(f"Questions: {len(groups)}")
    print(f"Answers: {answer_number}")
    print(f"Workbook: {workbook_path}")
    print(f"Mapping: {mapping_path}")


if __name__ == "__main__":
    main()
