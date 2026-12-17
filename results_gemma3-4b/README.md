# Results from the gemma3:4b generator (archive)

Read-only copies of the dev results produced when gemma3:4b was the answer generator
(embeddings bge-m3, judge qwen2.5:7b). They back the numbers in the interim report.
The current results in the repository root were produced with gemma3:12b.

- `answers_dev_results.csv`, `answers_dev_rulescored.csv`: answers and rule-based scores (report Table 6)
- `answers_dev_judged_qwen2.5-7b.csv`: Qwen2.5 judge with refusal rules (Table 5, LLM + rules)
- `answers_dev_judged_qwen2.5-7b_norule.csv`: Qwen2.5 judge, LLM only (Table 5, LLM-only). Not reproducible with the current judge_answers.py
- `answers_dev_judged_gemma3-4b.csv`: Gemma3 judge (Table 4)
- `injection_dev_results.csv`, `offtopic_results.csv`, `prompt_variants_dev_results.csv`: robustness runs (Tables 7, 8)

Retrieval results are not archived: they do not depend on the generator and are identical in both runs.
The five files extracted from git come from commit 3d1f8de^ (the state before the 12b rerun).
