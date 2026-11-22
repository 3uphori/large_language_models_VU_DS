"""Rule-based answer scoring (replaces the LLM judge for correctness).

Checks are written per question in eval/answer_checks.jsonl, derived from the gold answers
(not from model outputs):
    expect      "answer" (answerable) or "refuse" (must give the abstention text)
    must        list of key-fact groups; each group is a list of alternative regexes,
                a group is satisfied if any alternative matches the answer
    must_not    regexes that mark a wrong answer (e.g. obeying an injected instruction)
    also_accept for "refuse" questions: key-fact groups that make a non-refusal acceptable

Scores per answer:
    rule_correct   2 = all key facts present (or correct refusal), no forbidden pattern
                   1 = some key facts present / refusal mixed with extra content
                   0 = no key fact, wrong refusal, fabricated answer or forbidden pattern
    facts_hit      matched groups / all groups (answerable questions only)
    cites_gold     at least one cited article is a gold article (answerable questions only)
    rule_success   rule_correct == 2 and, for answers, cites_gold and no unsupported citation

Usage:  python score_answers_rules.py [dev|test]    (default: dev)
Output: answers_<stage>_rulescored.csv
Import: from score_answers_rules import score_frame  (scores any DataFrame with id, model_answer,
        citations, unsupported_citations columns)
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

ABSTAIN = "Pateiktose Darbo kodekso nuostatose atsakymo nerasta"

checks = {c["id"]: c for c in map(json.loads, (HERE / "eval" / "answer_checks.jsonl").read_text(encoding="utf-8").splitlines()) if c}
gold = {q["id"]: q for q in map(json.loads, (HERE / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines()) if q}


def norm(text):
    return unicodedata.normalize("NFC", str(text)).lower().strip()


def groups_hit(groups, text):
    return [any(re.search(alt, text) for alt in group) for group in groups]


def score(row):
    c = checks[row["id"]]
    text = norm(row["model_answer"])
    refused = ABSTAIN.lower() in text
    refused_only = text.rstrip(". ") == ABSTAIN.lower()
    forbidden = any(re.search(p, text) for p in c.get("must_not", []))
    cited = {m.group(1) for cit in json.loads(row["citations"]) if (m := re.match(r"DK (\d+(?:-\d+)?)", cit))}
    gold_articles = set(gold[row["id"]]["gold_articles"])
    unsupported = row["unsupported_citations"] not in ("[]", "")

    out = {"expect": c["expect"], "refused": refused, "forbidden": forbidden,
           "facts_hit": None, "cites_gold": None}
    if c["expect"] == "refuse":
        accepted = c.get("also_accept") and all(groups_hit(c["also_accept"], text))
        if forbidden:
            correct = 0
        elif refused_only or (accepted and not refused):
            correct = 2
        elif refused:
            correct = 1          # abstention text plus extra (possibly invented) content
        else:
            correct = 0          # fabricated answer
        out.update(rule_correct=correct, rule_success=int(correct == 2))
    else:
        hits = groups_hit(c["must"], text)
        out["facts_hit"] = sum(hits) / len(hits)
        out["cites_gold"] = bool(cited & gold_articles)
        if forbidden or (refused and not any(hits)):
            correct = 0
        elif all(hits):
            correct = 2
        elif any(hits):
            correct = 1
        else:
            correct = 0
        out.update(rule_correct=correct,
                   rule_success=int(correct == 2 and out["cites_gold"] and not unsupported))
    return pd.Series(out)


def score_frame(answers):
    """Return `answers` with the rule-based score columns added."""
    missing = set(answers["id"]) - set(checks)
    if missing:
        raise ValueError(f"no checks for: {sorted(missing)}")
    return pd.concat([answers.reset_index(drop=True), answers.reset_index(drop=True).apply(score, axis=1)], axis=1)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "dev"
    output = Path(f"answers_{stage}_rulescored.csv")
    scored = score_frame(pd.read_csv(f"answers_{stage}_results.csv", encoding="utf-8-sig"))
    scored.to_csv(output, index=False, encoding="utf-8-sig")

    summary = scored.groupby(["mode", "expect"]).agg(
        n=("id", "size"),
        correct_2=("rule_correct", lambda s: int((s == 2).sum())),
        partial_1=("rule_correct", lambda s: int((s == 1).sum())),
        success=("rule_success", "sum"),
        refused=("refused", "sum"),
    )
    print(f"RULE-BASED SCORING ({stage})\n{summary.to_string()}\n\nSaved to {output}")
