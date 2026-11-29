"""Analyze existing development/test RAG outputs without calling Ollama.

Run from the repository root:
    python analyze_rag_evaluation.py

Requires: answers_dev_rulescored.csv and/or answers_test_rulescored.csv
Optional: retrieval_dev_results.csv and retrieval_test_results.csv
Outputs: outputs/evaluation_analysis/*.csv

Automatic answer metrics are heuristic. This does not validate citation evidence.
Do not use held-out test findings to tune the RAG system.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

MODES = ("dense", "bm25", "hybrid")
HIT_COLS = ("hit@1", "hit@3", "hit@5", "mrr")


def load_answers(root: Path) -> pd.DataFrame:
    frames = []
    for stage in ("dev", "test"):
        p = root / f"answers_{stage}_rulescored.csv"
        if not p.is_file():
            print(f"Not present, skipping: {p}")
            continue
        frame = pd.read_csv(p, encoding="utf-8-sig")
        required = {"id", "mode", "expect", "rule_correct", "rule_success", "refused",
                    "question", "model_answer", "gold_answer", "retrieved_articles"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing columns in {p}: {sorted(missing)}")
        if frame.duplicated(["id", "mode"]).any():
            raise ValueError(f"Duplicate id/mode rows in {p}")
        frame["stage"] = stage
        frame["refused"] = frame["refused"].astype(str).str.strip().str.lower().isin(["true", "1"])
        frame["rule_success"] = pd.to_numeric(frame["rule_success"], errors="raise").astype(int)
        frame["rule_correct"] = pd.to_numeric(frame["rule_correct"], errors="raise").astype(int)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No answers_{dev,test}_rulescored.csv files found")
    return pd.concat(frames, ignore_index=True)


def load_retrieval(root: Path) -> pd.DataFrame:
    frames = []
    for stage in ("dev", "test"):
        p = root / f"retrieval_{stage}_results.csv"
        if not p.is_file():
            continue
        f = pd.read_csv(p, encoding="utf-8-sig")
        missing = {"id", "mode", *HIT_COLS} - set(f.columns)
        if missing:
            raise ValueError(f"Missing retrieval columns in {p}: {sorted(missing)}")
        if f.duplicated(["id", "mode"]).any():
            raise ValueError(f"Duplicate id/mode rows in {p}")
        f["stage"] = stage
        frames.append(f)
    if not frames:
        return pd.DataFrame(columns=["stage", "id", "mode", *HIT_COLS])
    return pd.concat(frames, ignore_index=True)


def summarize_answers(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (stage, mode), g in df.groupby(["stage", "mode"], sort=True):
        answerable = g[g.expect == "answer"]
        unanswerable = g[g.expect == "refuse"]
        rows.append({
            "stage": stage, "mode": mode, "n_questions": len(g),
            "n_answerable": len(answerable), "n_unanswerable": len(unanswerable),
            "rule_success_count": int(g.rule_success.sum()),
            "rule_success_rate": round(g.rule_success.mean(), 4),
            "answerable_rule_success_rate": round(answerable.rule_success.mean(), 4) if len(answerable) else None,
            "wrong_refusal_count": int(answerable.refused.sum()),
            "wrong_refusal_rate": round(answerable.refused.mean(), 4) if len(answerable) else None,
            "unanswerable_refused_count": int(unanswerable.refused.sum()),
            "unanswerable_refusal_rate": round(unanswerable.refused.mean(), 4) if len(unanswerable) else None,
            "mean_latency_s": round(pd.to_numeric(g.get("latency_total_s"), errors="coerce").mean(), 3)
            if "latency_total_s" in g else None,
        })
    return pd.DataFrame(rows)


def summarize_retrieval(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    return (df.groupby(["stage", "mode"])[list(HIT_COLS)]
            .agg("mean").round(4).reset_index()
            .merge(df.groupby(["stage", "mode"]).size().rename("n_scored").reset_index(),
                   on=["stage", "mode"]))


def paired_results(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stage, g in df.groupby("stage"):
        for a, b in (("dense", "hybrid"), ("dense", "bm25"), ("hybrid", "bm25")):
            aa = g[g["mode"] == a].set_index("id")["rule_success"]
            bb = g[g["mode"] == b].set_index("id")["rule_success"]
            common = aa.index.intersection(bb.index)
            if len(common) == 0:
                continue
            x, y = aa.loc[common].astype(bool), bb.loc[common].astype(bool)
            rows.append({"stage": stage, "method_A": a, "method_B": b,
                         "paired_questions": len(common), "both_success": int((x & y).sum()),
                         "A_only_success": int((x & ~y).sum()),
                         "B_only_success": int((~x & y).sum()),
                         "neither_success": int((~x & ~y).sum()),
                         "success_rate_difference_A_minus_B": round(x.mean() - y.mean(), 4)})
    return pd.DataFrame(rows)


def combined_diagnostics(answers: pd.DataFrame, retrieval: pd.DataFrame) -> pd.DataFrame:
    cols = ["stage", "id", "mode", "expect", "rule_correct", "rule_success", "refused",
            "question", "gold_answer", "model_answer", "retrieved_articles"]
    extra = [c for c in ["category", "citations", "unsupported_citations"] if c in answers.columns]
    base = answers[cols + extra].copy()
    if not retrieval.empty:
        merged = base.merge(retrieval[["stage", "id", "mode", *HIT_COLS]],
                            on=["stage", "id", "mode"], how="left", validate="one_to_one")
    else:
        merged = base
        for c in HIT_COLS:
            merged[c] = float("nan")
    def label(r):
        if r["expect"] == "answer" and r["refused"]:
            return "answerable_question_refused"
        if r["expect"] == "refuse" and not r["refused"]:
            return "unanswerable_question_answered"
        if r["rule_success"] == 1:
            return "automatic_rule_success"
        if pd.notna(r["hit@5"]) and r["hit@5"] == 0 and r["expect"] == "answer":
            return "no_gold_article_in_top5"
        if pd.notna(r["hit@5"]) and r["hit@5"] == 1 and r["expect"] == "answer":
            return "gold_article_present_but_rule_failed"
        return "other_rule_failure"
    merged["diagnostic_flag"] = merged.apply(label, axis=1)
    # Flags suggest what to review; they are NOT definitive cause attribution.
    return merged


def review_sample(df: pd.DataFrame, n_questions: int) -> pd.DataFrame:
    """Deterministic question-level sample; same sampled questions across all methods."""
    pieces = []
    for stage in ("dev", "test"):
        stage_df = df[df.stage == stage]
        if stage_df.empty:
            continue
        by_question = []
        for question_id, rows in stage_df.groupby("id"):
            wrong_refusal = int(((rows.expect == "answer") & rows.refused).any())
            mixed_outcome = int(rows.rule_success.nunique() > 1)
            failed_all = int((rows.rule_success == 0).all())
            category = rows["category"].iloc[0] if "category" in rows else ""
            by_question.append((question_id, wrong_refusal, mixed_outcome, failed_all, category))
        groups = [[], [], [], []]
        for item in by_question:
            _id, refused, mixed, all_failed, _cat = item
            bucket = 0 if refused else 1 if mixed else 2 if all_failed else 3
            groups[bucket].append(item)
        for g in groups:
            g.sort(key=lambda z: hashlib.sha256((stage + ":" + z[0]).encode()).hexdigest())
        chosen = []
        # Round-robin ensures the review does not consist solely of refusals.
        while len(chosen) < n_questions and any(groups):
            for group in groups:
                if group and len(chosen) < n_questions:
                    chosen.append(group.pop(0)[0])
        sample = stage_df[stage_df.id.isin(chosen)].copy()
        sample["review_priority"] = sample["diagnostic_flag"]
        sample["human_content_0_1_2"] = ""
        sample["human_source_support_true_false"] = ""
        sample["evidence_checked"] = ""
        sample["review_notes"] = ""
        sample["sample_method"] = "stratified_diagnostic_sample_not_random"
        pieces.append(sample)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("outputs/evaluation_analysis"))
    ap.add_argument("--review-questions-per-split", type=int, default=8)
    args = ap.parse_args()
    if args.review_questions_per_split < 1:
        ap.error("--review-questions-per-split must be positive")
    root = args.root.resolve()
    out = args.out if args.out.is_absolute() else root / args.out
    out.mkdir(parents=True, exist_ok=True)
    a = load_answers(root)
    r = load_retrieval(root)
    tables = {
        "answer_summary.csv": summarize_answers(a),
        "retrieval_summary.csv": summarize_retrieval(r),
        "paired_method_comparison.csv": paired_results(a),
    }
    diag = combined_diagnostics(a, r)
    tables["diagnostic_flags.csv"] = diag
    tables["human_review_sample.csv"] = review_sample(diag, args.review_questions_per_split)
    # Preserve annotations on reruns; never silently discard completed human work.
    review_path = out / "human_review_sample.csv"
    if review_path.is_file() and not tables["human_review_sample.csv"].empty:
        old = pd.read_csv(review_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        keys = ["stage", "id", "mode", "model_answer"]
        annotation_cols = ["human_content_0_1_2", "human_source_support_true_false",
                           "evidence_checked", "review_notes"]
        if set(keys + annotation_cols).issubset(old.columns):
            updated = tables["human_review_sample.csv"].drop(columns=annotation_cols).merge(
                old[keys + annotation_cols], on=keys, how="left", validate="one_to_one")
            updated[annotation_cols] = updated[annotation_cols].fillna("")
            tables["human_review_sample.csv"] = updated
    for filename, frame in tables.items():
        if frame.empty:
            print(f"Skipped {filename}: no corresponding input data")
            continue
        path = out / filename
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"Saved {path} ({len(frame)} rows)")
    print("\nAnswer summary (heuristic rule-based scoring):")
    print(tables["answer_summary.csv"].to_string(index=False))
    print("\nNote: review labels are blank; gold-article hits do not prove evidence support.")

if __name__ == "__main__":
    main()
