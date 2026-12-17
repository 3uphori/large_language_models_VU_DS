"""Report-ready held-out RAG summaries from existing CSVs; never calls Ollama.

Usage (from repository root, with the five saved held-out files present):
    python final_test_tables.py
Outputs: outputs/final_test_tables/*.csv
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

MODES = ("dense", "bm25", "hybrid")
EXPECTED_QUESTIONS = 65
EXPECTED_RETRIEVAL_QUESTIONS = 47


def _read(root: Path, filename: str) -> pd.DataFrame:
    path = root / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Put this script in the folder with the saved test CSV files.")
    return pd.read_csv(path, encoding="utf-8-sig")


def _validate(df: pd.DataFrame, name: str, expected_n: int) -> None:
    if not {"id", "mode"}.issubset(df.columns):
        raise ValueError(f"{name} missing 'id' or 'mode' columns")
    if df.duplicated(["id", "mode"]).any():
        raise ValueError(f"{name} has duplicated (id, mode) pairs")
    for mode in MODES:
        part = df[df["mode"] == mode]
        if len(part) != expected_n:
            raise ValueError(f"{name}: {mode} has {len(part)} rows, expected {expected_n}")
    if set(df["mode"]) != set(MODES):
        raise ValueError(f"{name}: unexpected retrieval modes {set(df['mode'])}")
    ids = {frozenset(df[df["mode"] == mode]["id"]) for mode in MODES}
    if len(ids) != 1:
        raise ValueError(f"{name}: question IDs differ across retrieval methods")


def _pct(value: float) -> float:
    return round(100 * value, 1)


def generate_tables(root: str | Path = ".", show: bool = True) -> dict[str, pd.DataFrame]:
    root = Path(root)
    answers = _read(root, "answers_test_results.csv")
    rules = _read(root, "answers_test_rulescored.csv")
    judge = _read(root, "answers_test_judged_qwen2.5-7b.csv")
    retrieval = _read(root, "retrieval_test_results.csv")
    for label, df, n in [("answers", answers, 65), ("rules", rules, 65), ("Qwen+rules", judge, 65), ("retrieval", retrieval, 47)]:
        _validate(df, label, n)
    if set(zip(answers.id, answers['mode'])) != set(zip(rules.id, rules['mode'])) or set(zip(answers.id, answers['mode'])) != set(zip(judge.id, judge['mode'])):
        raise ValueError("Answer IDs do not match across the answer and scoring files")

    retrieval_rows, scoring_rows, resource_rows, provenance_rows = [], [], [], []
    for mode in MODES:
        r = retrieval.loc[retrieval['mode'].eq(mode)]
        a = answers.loc[answers['mode'].eq(mode)]
        s = rules.loc[rules['mode'].eq(mode)]
        j = judge.loc[judge['mode'].eq(mode)]
        retrieval_rows.append({
            "mode": mode, "n_gold_questions": len(r),
            "hit_at_1_n": int(r['hit@1'].sum()), "hit_at_1_pct": _pct(r['hit@1'].mean()),
            "hit_at_3_n": int(r['hit@3'].sum()), "hit_at_3_pct": _pct(r['hit@3'].mean()),
            "hit_at_5_n": int(r['hit@5'].sum()), "hit_at_5_pct": _pct(r['hit@5'].mean()),
            "mrr": round(r['mrr'].mean(), 3)
        })
        scoring_rows.append({
            "mode": mode, "n_answers": len(a),
            "rule_success_n": int(s['rule_success'].sum()),
            "rule_success_pct": _pct(s['rule_success'].mean()),
            "rule_mean_correctness_0_2": round(s['rule_correct'].mean(), 3),
            "qwen_rules_success_n": int(j['task_success'].sum()),
            "qwen_rules_success_pct": _pct(j['task_success'].mean()),
            "qwen_rules_mean_correctness_0_2": round(j['correctness'].mean(), 3),
            "qwen_rules_source_support_n": int(j['source_support'].sum()),
            "qwen_rules_source_support_pct": _pct(j['source_support'].mean()),
            "qwen_llm_n": int(j['scored_by'].eq('llm').sum()),
            "refusal_rule_n": int(j['scored_by'].eq('rule').sum()),
        })
        tok = pd.to_numeric(a['prompt_tokens'], errors='coerce') + pd.to_numeric(a['output_tokens'], errors='coerce')
        resource_rows.append({
            "mode": mode, "n_answers": len(a),
            "latency_mean_s": round(a['latency_total_s'].mean(), 2),
            "latency_median_s": round(a['latency_total_s'].median(), 2),
            "latency_sum_min": round(a['latency_total_s'].sum() / 60, 2),
            "prompt_tokens_mean": round(a['prompt_tokens'].mean(), 1),
            "output_tokens_mean": round(a['output_tokens'].mean(), 1),
            "total_tokens_mean": round(tok.mean(), 1),
            "prompt_tokens_sum": int(a['prompt_tokens'].sum()),
            "output_tokens_sum": int(a['output_tokens'].sum()),
        })

    # Report paired disagreements as counts, not significance claims.
    merged = rules[['id','mode','rule_success']].merge(
        judge[['id','mode','task_success']], on=['id','mode'], validate='one_to_one'
    )
    disagreement_rows = []
    for mode in MODES:
        m = merged[merged['mode'].eq(mode)]
        disagreement_rows.append({
            "mode":mode, "n_answers":len(m),
            "both_success":int(((m.rule_success==1)&(m.task_success==1)).sum()),
            "rule_only_success":int(((m.rule_success==1)&(m.task_success==0)).sum()),
            "qwen_rules_only_success":int(((m.rule_success==0)&(m.task_success==1)).sum()),
            "both_failure":int(((m.rule_success==0)&(m.task_success==0)).sum()),
            "success_agreement_pct":_pct((m.rule_success==m.task_success).mean()),
        })

    tables = {
        'retrieval_test_summary':pd.DataFrame(retrieval_rows),
        'answer_test_summary':pd.DataFrame(scoring_rows),
        'efficiency_test_summary':pd.DataFrame(resource_rows),
        'scorer_disagreement_test_summary':pd.DataFrame(disagreement_rows),
    }
    outdir = root / 'outputs' / 'final_test_tables'
    outdir.mkdir(parents=True,exist_ok=True)
    for name, df in tables.items():
        df.to_csv(outdir / f'{name}.csv', index=False, encoding='utf-8-sig')
        if show:
            print(f'\n{name}  ->  {outdir / (name+".csv")}')
            print(df.to_string(index=False))
    if show:
        print('\nNote: percentages use 65 test answers per method; retrieval metrics use 47 gold-labelled questions per method.')
        print('Qwen+rules scores combine actual Qwen evaluations and deterministic refusal rules.')
        print('Resource measurements cover saved answer generation/retrieval, NOT the additional Qwen scoring stage.')
    return tables


if __name__ == '__main__':
    generate_tables()
