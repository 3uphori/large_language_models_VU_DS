"""Run the Labour Code RAG test split from the project root.

First run the notebook through chunking to generate data/processed/chunks.jsonl.
Then run: python evaluate_heldout.py --notebook project.ipynb
Rerun the same command to resume an interrupted run.
"""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

MODES = ("dense", "bm25", "hybrid")
QUESTIONS = Path("eval/questions.jsonl")
CHECKS = Path("eval/answer_checks.jsonl")
CHUNKS = Path("data/processed/chunks.jsonl")
STATE = Path("heldout_test_run.json")


def read_config(notebook):
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    setup = next(cell for cell in cells if cell.get("id") == "setup_config")
    for node in ast.parse("".join(setup["source"])).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "CONFIG"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"No CONFIG assignment in {notebook}")


def write_atomic(path, write, encoding="utf-8"):
    with NamedTemporaryFile(
        mode="w", encoding=encoding, newline="", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("w", encoding=encoding, newline="") as stream:
            write(stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def retrieval_row(answer_row, question, hits):
    gold = set(question["gold_articles"])
    first_rank = min(
        (hit["rank"] for hit in hits if gold.intersection(hit["articles"])),
        default=None,
    )
    return {
        **{key: answer_row[key] for key in ("id", "mode", "question", "retrieved_articles")},
        "gold_articles": ",".join(question["gold_articles"]),
        **{f"hit@{k}": int(first_rank is not None and first_rank <= k) for k in (1, 3, 5)},
        "mrr": 1 / first_rank if first_rank is not None else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=Path("project.ipynb"))
    args = parser.parse_args()

    import dkfunc
    import ollama
    import pandas as pd
    import score_answers_rules as scorer

    config = read_config(args.notebook)
    if config["top_k"] != 5:
        raise ValueError("The notebook's Hit@5 analysis expects top_k=5.")

    labeled = dkfunc.load_questions(QUESTIONS, only_filled=False)
    by_id = {q["id"]: q for q in labeled}
    if len(by_id) != len(labeled):
        raise ValueError("Duplicate question IDs in eval/questions.jsonl.")
    questions = [q for q in labeled if q["split"] == "test"]
    if not questions or any(not q["question"].strip() for q in questions):
        raise ValueError("Complete the held-out question set before evaluating.")
    if not any(q["gold_articles"] for q in questions):
        raise ValueError("The test split has no gold articles for retrieval scoring.")
    missing = {q["id"] for q in questions} - scorer.checks.keys()
    if missing:
        raise ValueError(f"Missing answer checks for {sorted(missing)}")
    cross_split = []
    for q in labeled:
        parent = q.get("paraphrase_of")
        if parent and parent not in by_id:
            raise ValueError(f"Unknown paraphrase reference for {q['id']}: {parent}")
        if parent and by_id[parent]["split"] != q["split"]:
            cross_split.append([q["id"], parent])
    if cross_split:
        raise ValueError(f"Paraphrases cross the development/test split: {cross_split}")

    installed = {model.model: model.digest for model in ollama.list().models}
    model_names = [config[key] for key in ("embed_model", "gen_model")]
    digests = {}
    for name in model_names:
        tag = name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"
        digest = installed.get(tag) or installed.get(name)
        if not digest:
            raise ValueError(f"Required Ollama model missing: run ollama pull {name}")
        digests[name] = digest

    inputs = [QUESTIONS, CHECKS, CHUNKS, Path(dkfunc.__file__),
              Path(scorer.__file__), Path(__file__)]
    manifest = {
        "split": "test",
        "config": config,
        "modes": list(MODES),
        "ollama_model_digests": digests,
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in inputs},
    }
    state = {"manifest": manifest, "results": []}
    if STATE.exists():
        state = json.loads(STATE.read_text(encoding="utf-8"))
        if state["manifest"] != manifest:
            raise ValueError(
                f"Inputs changed since {STATE} was created. Archive the previous "
                "run and its CSVs before starting a new comparison."
            )

    jobs = [(q, mode) for mode in MODES for q in questions]
    expected = {(q["id"], mode) for q, mode in jobs}
    done = {(row["id"], row["mode"]) for row in state["results"]}
    if len(done) != len(state["results"]) or not done <= expected:
        raise ValueError(f"Invalid question/mode rows in {STATE}.")
    pending = [(q, mode) for q, mode in jobs if (q["id"], mode) not in done]

    if pending:
        chunks = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        available_articles = {article for chunk in chunks for article in chunk["articles"]}
        missing_articles = {article for q in questions for article in q["gold_articles"]}
        missing_articles -= available_articles
        if missing_articles:
            raise ValueError(f"Gold articles absent from the index: {sorted(missing_articles)}")
        index = dkfunc.build_index(chunks, config, cache_dir=CHUNKS.parent)

        for number, (q, mode) in enumerate(pending, start=len(done) + 1):
            print(f"[{number}/{len(jobs)}] {mode}: {q['id']}", flush=True)
            result = dkfunc.answer(index, q["question"], mode=mode, k=config["top_k"])
            state["results"].append({"id": q["id"], "mode": mode, "result": result})
            write_atomic(STATE, lambda stream: json.dump(state, stream, ensure_ascii=False))

    answers, retrieval = [], []
    for saved in state["results"]:
        q = by_id[saved["id"]]
        result = saved["result"]
        hits = result["retrieved"]
        row = {
            "id": q["id"], "mode": saved["mode"], "category": q["category"],
            "question": q["question"], "gold_answer": q["gold_answer"],
            "model_answer": result["answer"], "abstained": int(result["abstained"]),
            "citations": json.dumps(result["citations"], ensure_ascii=False),
            "unsupported_citations": json.dumps(result["unsupported_citations"], ensure_ascii=False),
            "retrieved_articles": json.dumps([hit["articles"] for hit in hits], ensure_ascii=False),
            "latency_total_s": result["latency_total_s"],
            "prompt_tokens": result["prompt_tokens"], "output_tokens": result["output_tokens"],
        }
        answers.append(row)
        if q["gold_articles"]:
            retrieval.append(retrieval_row(row, q, hits))

    answer_frame = pd.DataFrame(answers)
    scored = scorer.score_frame(answer_frame)
    outputs = {
        "retrieval_test_results.csv": pd.DataFrame(retrieval),
        "answers_test_results.csv": answer_frame,
        "answers_test_rulescored.csv": scored,
    }
    for filename, frame in outputs.items():
        write_atomic(Path(filename), lambda stream: frame.to_csv(stream, index=False), "utf-8-sig")
        print(f"{filename}: {len(frame)} rows")
    summary = scored.groupby(["mode", "expect"]).agg(
        n=("id", "size"),
        correct=("rule_correct", lambda scores: scores.eq(2).sum()),
        rule_success=("rule_success", "sum"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
