"""Prompt ablation: how the abstention rule affects answers (dev, CONFIG retrieval mode).

Rule 3 of dkfunc.system_prompt is swapped for each variant; everything else stays fixed:
    original        the template's rule: "If the excerpts do not contain the answer, reply exactly ..."
    last_resort     the current rule (fix 1): abstain only if NONE of the excerpts relate
    quote_first     last_resort + output format: quote the best sentence (ŠALTINIS), then answer (ATSAKYMAS)
    fact_check      draft: answer when an excerpt states the requested fact, abstain when the excerpts
                    only mention the topic

Output: prompt_variants_dev_results.csv (resumes from rows already saved); scored with
score_answers_rules.score_frame in the notebook (section 13).
Usage:  python evaluate_prompt_variants.py
"""

import ast
import csv
import json
import re
from pathlib import Path

import dkfunc

OUTPUT = Path("prompt_variants_dev_results.csv")


def load_config():
    """Read CONFIG from the setup cell of project.ipynb (same as the other evaluation scripts)."""
    notebook = json.loads(Path("project.ipynb").read_text(encoding="utf-8"))
    setup = next(c for c in notebook["cells"] if c.get("id") == "setup_config")
    match = re.search(r"(?ms)^CONFIG = (\{.*?^\})", "".join(setup["source"]))
    if match is None:
        raise ValueError("CONFIG not found in project.ipynb")
    return ast.literal_eval(match.group(1))


CONFIG = load_config()
CURRENT = dkfunc.system_prompt  # keep a reference before patching
RULE3 = re.compile(r"^3\. .*$", re.MULTILINE)


def with_rule3(rule):
    def prompt(abstain_text):
        base = CURRENT(abstain_text)
        out, n = RULE3.subn(lambda _: rule.format(a=abstain_text), base)
        assert n == 1, "rule 3 not found in dkfunc.system_prompt"
        return out
    return prompt


ORIGINAL = '3. If the excerpts do not contain the answer, reply exactly: "{a}"'
LAST_RESORT = ('3. Abstain only as a last resort. If at least one excerpt is relevant to the question, answer from it, '
               'even partially, and say what is missing. Only if NONE of the excerpts relate to the question, reply exactly: "{a}"')
FACT_CHECK = (
    '3. Before answering, check whether any excerpt states the specific fact the question asks for '
    '(a number, duration, condition, right or obligation).\n'
    '   - If yes: answer from that excerpt with its citation, even if other parts of the question are not '
    'covered, and say briefly what is missing.\n'
    '   - If the excerpts only mention the topic but do not state the requested fact, or no excerpt relates '
    'to the question, reply exactly: "{a}"'
)


def quote_first(abstain_text):
    return with_rule3(LAST_RESORT)(abstain_text) + f'''

Output format (always):
ŠALTINIS: copy word-for-word the one sentence from the excerpts that best answers the question, followed by its label, e.g. "..." [DK 126 str. 2 d.]. If no excerpt relates to the question, write ŠALTINIS: nėra.
ATSAKYMAS: the answer based on that sentence, with citations. If ŠALTINIS is "nėra", write exactly: "{abstain_text}"'''


VARIANTS = {"original": with_rule3(ORIGINAL), "last_resort": with_rule3(LAST_RESORT), "quote_first": quote_first,
            "fact_check": with_rule3(FACT_CHECK)}

questions = dkfunc.load_questions("eval/questions.jsonl", split="dev")
with open("data/processed/chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f if line.strip()]
index = dkfunc.build_index(chunks, CONFIG, cache_dir="data/processed")
mode = CONFIG["retrieval_mode"]

fields = ["id", "variant", "mode", "category", "question", "gold_answer", "model_answer", "abstained",
          "citations", "unsupported_citations", "retrieved_articles", "latency_total_s", "prompt_tokens", "output_tokens"]

completed = set()
if OUTPUT.exists():
    with OUTPUT.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise ValueError(f"Existing {OUTPUT} has different columns")
        completed = {(r["id"], r["variant"]) for r in reader}

total = len(questions) * len(VARIANTS)
print(f"Total: {total}; already completed: {len(completed)}")
try:
    for name, prompt_fn in VARIANTS.items():
        dkfunc.system_prompt = prompt_fn  # dkfunc.answer looks the prompt up at call time
        for q in questions:
            if (q["id"], name) in completed:
                continue
            print(f"[{len(completed) + 1}/{total}] {name} - {q['id']}", flush=True)
            r = dkfunc.answer(index, q["question"], mode=mode, k=CONFIG["top_k"])
            # quote_first: only the ATSAKYMAS part is the answer shown to the user
            final = r["answer"].split("ATSAKYMAS:", 1)[1].strip() if "ATSAKYMAS:" in r["answer"] else r["answer"]
            row = {
                "id": q["id"], "variant": name, "mode": mode, "category": q["category"],
                "question": q["question"], "gold_answer": q["gold_answer"], "model_answer": r["answer"],
                "abstained": CONFIG["abstain_text"].rstrip(".") in final,
                "citations": json.dumps(r["citations"], ensure_ascii=False),
                "unsupported_citations": json.dumps(r["unsupported_citations"], ensure_ascii=False),
                "retrieved_articles": json.dumps([h["articles"] for h in r["retrieved"]], ensure_ascii=False),
                "latency_total_s": r["latency_total_s"], "prompt_tokens": r["prompt_tokens"],
                "output_tokens": r["output_tokens"],
            }
            new_file = not OUTPUT.exists()
            with OUTPUT.open("a", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
            completed.add((q["id"], name))
finally:
    dkfunc.system_prompt = CURRENT

print(f"\nCompleted: {len(completed)}/{total}\nResults saved to {OUTPUT}")
