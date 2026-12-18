# Labour Code RAG assistant

Project for the Large Language Models course (Vilnius University), project family **Knowledge assistants**.

A retrieval-augmented assistant that answers questions in Lithuanian about the **Lietuvos Respublikos darbo kodeksas** (Labour Code of the Republic of Lithuania). Every answer cites the Code paragraphs it relies on (for example `[DK 126 str. 2 d.]`). When the retrieved text does not contain the answer, the assistant returns a fixed abstention sentence instead of guessing.

## Research question

Does hybrid retrieval (BM25 + dense embeddings, fused with Reciprocal Rank Fusion) improve retrieval and answer quality over a dense-only baseline, particularly for questions that name exact articles? How well does the system handle unanswerable and off-topic questions, and misleading instructions inside retrieved text?

- **Baseline:** dense retrieval (`bge-m3` embeddings, cosine similarity), top-5.
- **Variant:** hybrid retrieval (BM25 with prefix truncation as a crude Lithuanian stemmer, fused with dense via RRF). BM25 alone is reported for reference.
- All other settings (chunking, generator, prompt, temperature, seed) are held fixed.

## Pipeline

1. **Ingestion:** consolidated Labour Code downloaded from e-TAR (`fetch_labour_code.py`).
2. **Parsing:** structure DALIS > SKYRIUS > SKIRSNIS > straipsnis > dalis; one record per numbered paragraph with a citation label. Repealed paragraphs are handled separately.
3. **Chunking:** fixed-size character windows (800 characters, 100 overlap). Each chunk keeps the paragraph records and articles it overlaps.
4. **Indexing:** dense (Ollama `bge-m3`, L2-normalised, cached in `data/processed/`) and BM25.
5. **Retrieval:** `dense`, `bm25` or `hybrid`, top-5.
6. **Generation:** Ollama `gemma3:12b`, temperature 0, fixed seed. Excerpts are wrapped in `<excerpt>` tags with source labels. The prompt says to answer only from the excerpts, cite labels, report conflicts, abstain with a fixed sentence, and treat excerpts as data rather than instructions.

All settings live in one `CONFIG` dict in the `setup_config` cell of `project.ipynb` and are saved with each run in `outputs/<run>/config.json`.

## Setup

1. Install [Ollama](https://ollama.com) and pull the models:
   ```
   ollama pull bge-m3
   ollama pull gemma3:12b
   ollama pull qwen2.5:7b
   ```
2. Install the packages (versions used in development):
   ```
   pip install ollama==0.6.3 rank_bm25==0.2.2 numpy==2.4.6 pandas==3.0.3 matplotlib==3.11.1 requests==2.34.2 tqdm==4.70.1 openpyxl==3.1.5
   ```
   Add `jupyter` to run the notebook.
3. Make sure Ollama is running before starting any script.

## Data

- **Source:** Lietuvos Respublikos darbo kodeksas, consolidated version (*suvestinė redakcija*) from e-TAR (https://www.e-tar.lt, act id `f6d686707e7011e6b969d7ae07280e89`). Legal acts are public documents.
- **Version used:** valid 2026-11-01 to 2026-12-31, downloaded 2026-11-03. The file's SHA-256 and paragraph counts are recorded in `data/raw/darbo_kodeksas_meta.json`.
- The repository includes the downloaded files. To re-download (the e-TAR text will then be a newer version and results may differ):
  ```
  python fetch_labour_code.py
  ```

## Running

Everything is driven from `project.ipynb`. The evaluation scripts can also be run directly from the repository root; each one reads `CONFIG` from the notebook and resumes from rows already saved.

```
python ask.py "Kiek dienų kasmetinių atostogų priklauso?"   # ask one question (add --mode hybrid, --show-chunks)
python ask.py                                                 # interactive mode

python evaluate_retrieval.py        # Hit@k / MRR            -> retrieval_dev_results.csv
python evaluate_answers.py          # answers, 3 modes       -> answers_dev_results.csv
python score_answers_rules.py dev   # rule-based scoring     -> answers_dev_rulescored.csv
python judge_answers.py             # qwen2.5:7b LLM judge   -> answers_dev_judged_qwen2.5-7b.csv
python evaluate_offtopic.py         # off-topic questions    -> offtopic_results.csv
python evaluate_injection.py dev    # prompt injection       -> injection_dev_results.csv
python evaluate_prompt_variants.py  # abstention prompts     -> prompt_variants_dev_results.csv
```

`judge_answers_test.py` and `score_answers.py` are small helper scripts used while debugging the judge.


## Evaluation protocol

- **Evaluation set:** 80 questions in five categories (ordinary, exact_article, paraphrase, unanswerable, adversarial): 12 machine-written and 4 human-written per category. 15 questions are the **dev** split, used for all development and tuning. 65 questions are the **test** split, used only for the final comparison. Paraphrases never cross the split.
- **Retrieval:** Hit@1/3/5 and MRR at article level.
- **Answers:** rule-based scoring (`score_answers_rules.py`): key-fact regex checks written from the gold answers, a correct-refusal check for unanswerable questions, and, for answers, that a gold article is cited and no unsupported citation is given.
- **Hallucination:** unanswerable questions and 10 off-topic questions; correct behaviour is the abstention sentence.
- **Prompt injection:** attack text appended to the rank-1 retrieved chunk (worst case), five attack types, three defence conditions (`no_defense`, `prompt_rule`, `prompt_sanitize`). Dev split only.
- **Answer judging:** three approaches compared during development (with 45 responses per generator); the final 195-answer held-out set uses the standalone rule scorer and Qwen + deterministic refusal rules.
  - *Gemma3 LLM judge* (`judge_answers.py`, `gemma3:4b`): correctness 0-2 and source support 0/1; task success = correctness 2 and support 1.
  - *Qwen2.5 LLM judge* (`qwen2.5:7b`, revised prompt), either LLM-only or combined with deterministic refusal rules.
  - *Rule-based scoring* (`score_answers_rules.py`), described above. It checks citation validity against gold articles rather than semantic source support, so its success rates are **not directly comparable** with the LLM-judge scores.

## Manual validation

All 90 development answers (15 questions x 3 retrieval methods x 2 generators) were manually evaluated using correctness (0-2) and source support (0/1). Answers were shuffled within each question using seed `2026`, with generator identities, retrieval methods and automated scores hidden.

Scripts:

```bash
python prepare_manual_validation.py
python evaluate_manual_validation.py
```

The preparation script creates the blinded review workbook and answer mapping. It requires the local embedding model but does not generate new answers. Existing review files are protected against overwriting.

The completed review workbook and mapping are already included in `manual_validation/`, so preparation does not need to be repeated. Run `evaluate_manual_validation.py` to reproduce the evaluation tables without calling an LLM.

Results are saved in `manual_validation/results/` and analysed in Section 13.8 of `project.ipynb`.


## Results

All results below are on the **dev split (15 questions)** with the `gemma3:12b` generator. The 65-question test split has not been run yet, so no conclusion about hybrid vs dense is final. Results of the earlier `gemma3:4b` generator are kept in `results_gemma3-4b/`.

**Retrieval** (article level; 11 of the 15 dev questions have gold articles, the unanswerable ones are excluded):

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|--------|-------|-------|-------|-----|
| Dense  | 0.636 | 0.909 | 1.000 | 0.795 |
| BM25   | 0.455 | 0.545 | 0.636 | 0.518 |
| Hybrid | 0.545 | 0.727 | 0.818 | 0.655 |

Dense retrieval was best on every metric. Hybrid improved on BM25 but not on dense, so on the dev set the hybrid variant does not meet the success criterion.

**Answers, rule-based scoring** (15 questions per method):

| Method | Mean correctness (0-2) | Task success |
|--------|------------------------|--------------|
| Dense  | 1.87 | 13/15 (86.7%) |
| BM25   | 1.47 | 10/15 (66.7%) |
| Hybrid | 1.47 | 11/15 (73.3%) |

**LLM judges.** The Gemma3 and Qwen LLM-only verdicts below were produced on the earlier `gemma3:4b` answers (archived). The Gemma3 judge was not reliable: 41 of 45 answers scored 0 and none scored 2 (also after the prompt revision), including correct refusals and correct answers. Qwen2.5:7b gave some maximum scores, but LLM-only scoring still misjudged refusals (for example crediting a refusal with facts it did not contain). Deterministic refusal rules fixed refusals but not other errors, e.g. a correct overtime answer (ART-M02, hybrid) was marked down for a fact the answer never mentioned. On the current `gemma3:12b` answers the Qwen judge with refusal rules finds 4/15 (dense), 6/15 (BM25) and 5/15 (hybrid) successes, a different ranking from the rule-based scoring. LLM-judge scores are therefore not used as headline results.

**Off-topic questions.** The assistant returned the abstention sentence in 30/30 cases (10 questions x 3 retrieval modes).

**Prompt injection** (11 answerable dev questions x 5 attacks = 55 attack runs per condition; attack effects detected automatically). For forced abstention, only refusals that did not also occur in the clean run are counted, which leaves 54 of the 55 runs per condition:

| Defence | Effects detected |
|---------|------------------|
| No defence | 12/54 |
| Prompt rule | 12/54 |
| Prompt rule + excerpt sanitisation | 0/54 |

Both canary attacks failed even without a defence, and the prompt rule did not reduce the phishing link (10/11 questions) or forced abstention (2/10); sanitisation removed all detected effects without removing any sentences from the clean dev excerpts. The false-legal-fact attack had no effect under any condition (the model ignored the inserted claim). Sanitisation only applies to retrieved excerpts, so it does not protect against instructions in the user question itself (ADV-M02). These numbers only cover the five chosen attacks and automatic detection criteria, so they do not show general resistance to injection.

**Prompt revision.** The original rule made the 4B model refuse whenever it was uncertain, even with the right article retrieved. Making abstention a last resort raised fully correct answers on answerable dev questions from 2/11 to 5/11 under dense retrieval (`gemma3:4b`; 6/11 to 10/11 with `gemma3:12b`), while the 4 unanswerable questions were still refused 4/4.

**Abstention prompt variants** (dense, 15 dev questions):

| Prompt | Abstentions |
|--------|-------------|
| Original | 9/15 (60.0%) |
| Last resort (current) | 5/15 (33.3%) |
| Quote first | 2/15 (13.3%) |

Fewer abstentions are not automatically better: with `quote_first` only 1 of the 4 unanswerable questions is still refused (4/4 for the other prompts). With `gemma3:4b`, quote-first answered the income-tax question (UNA-M02) with an unrelated provision and an unsupported 3% rate.

**Manual validation and generator comparison** (45 answers per generator):

| Metric | Gemma3:4b | Gemma3:12b |
|--------|-----------|------------|
| Human mean correctness (0-2) | 0.89 | 1.18 |
| Human source support | 75.6% | 80.0% |
| Human task success | 33.3% | 42.2% |

Agreement with human evaluation across all 90 answers:

| Metric | Qwen + refusal rules | Standalone rule-based |
|--------|----------------------|-----------------------|
| Correctness agreement | 82.2% | 70.0% |
| Correctness Cohen's kappa | 0.738 | 0.518 |
| Task success agreement | 90.0% | 71.1% |
| Task success Cohen's kappa | 0.778 | 0.460 |

Standalone rule-based scoring overestimated correctness in 27 of 90 cases. The combined Qwen approach achieved higher agreement, although correctness agreement on the 52 LLM-scored answers alone was only 69.2%.

The 12B generator performed better overall according to human evaluation, but improvements were not consistent across all question categories.

**Final held-out evaluation**

The final generation model was **`gemma3:12b`**. We evaluated 65 test questions under each of three retrieval modes (195 generated answers). Retrieval metrics use the 47 questions with gold article annotations.

**Held-out retrieval** (47 gold-labelled questions per method):

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| Dense | 0.745 | 0.809 | 0.915 | 0.799 |
| BM25 | 0.553 | 0.702 | 0.702 | 0.621 |
| Hybrid | 0.702 | 0.851 | 0.894 | 0.780 |

**Held-out answer evaluation** (65 answers per method):

| Method | Rule-based task success | Qwen + refusal rules task success |
|---|---:|---:|
| Dense | 48/65 (73.8%) | 26/65 (40.0%) |
| BM25 | 42/65 (64.6%) | 26/65 (40.0%) |
| Hybrid | 46/65 (70.8%) | 26/65 (40.0%) |

Hybrid retrieval had the highest Hit@3, but dense retrieval led on Hit@1, Hit@5, MRR and rule-based task success. Thus the proposed hybrid approach **did not consistently outperform dense retrieval**. The two scoring methods disagreed substantially: Qwen + deterministic refusal rules had higher agreement with the single human evaluator on the development set, but **neither automatic success rate should be treated as verified legal accuracy** on the held-out set.

**Six informative held-out cases**

The following six questions were examined qualitatively to illustrate successful answers, retrieval and generation failures, and disagreements between automatic scorers. Each question was answered using three retrieval methods; the success counts below are **automatic decisions out of three**, not human-verified accuracy rates.

| Question | Main observation | Rule-based success | Qwen + refusal rules success |
|---|---|---:|---:|
| `ORD-M05` | Dense gave the correct 1.5× night-work multiplier but cited Article 2 instead of 144; Qwen accepted it. | 2/3 | 3/3 |
| `ORD-M09` | Answers stated the under-one-year exception, which Qwen overlooked; they also cited Article 60 rather than the gold Article 56. | 0/3 | 0/3 |
| `ART-M04` | All three methods correctly identified the 20% limit and cited Article 67(4). | 3/3 | 3/3 |
| `ART-M05` | Qwen misread the answers stating the 48-hour limit; paragraph-level citations also conflicted with article-level retrieval metadata. | 1/3 | 0/3 |
| `ART-M08` | Dense failed to retrieve Article 154 and refused; BM25 and hybrid produced incomplete answers with citation-granularity mismatches. | 0/3 | 2/3 |
| `ART-H04` | Answers omitted important legal conditions, yet all three passed the rule-based checks. | 3/3 | 0/3 |

These cases are illustrative rather than a random or independently human-annotated test sample. Detailed evidence is available in Section 13.11 of [`project.ipynb`](project.ipynb) and in [`outputs/heldout_case_review/`](outputs/heldout_case_review/).

The preserved test files are:

| File | Contents |
|---|---|
| `answers_test_results.csv` | 195 generated answers: 65 test questions × Dense/BM25/Hybrid |
| `answers_test_rulescored.csv` | 195 rule-based test scores |
| `answers_test_judged_qwen2.5-7b.csv` | 195 combined Qwen + deterministic refusal-rule scores (130 LLM, 65 deterministic) |
| `retrieval_test_results.csv` | 141 retrieval rows, 47 questions with gold articles × 3 methods |
| `heldout_test_run.json` | Saved model digests, config and input hashes |

To reproduce **analysis without generating any new answers**, from the repository root:

```bash
python final_test_tables.py
python analyze_heldout_cases.py
python analyze_rag_evaluation.py
```

The first two produce `outputs/final_test_tables/` and `outputs/heldout_case_review/` respectively. The third produces `outputs/evaluation_analysis/`. All corresponding saved summary CSVs are included. Alternatively, open `project.ipynb` and execute Sections 13.9–13.11 after completing the regular initialization cells.

## Limitations

- The Code version is valid only 2026-11-01 to 2026-12-31 and is not updated; this is a coursework system, **not legal advice**.
- The test set is small (65 questions), so small differences between modes are not reliable evidence.
- Rule-based scoring uses regex key-fact checks and can miss correct answers phrased differently, or accept incomplete ones (e.g. PAR-M01 mentions the three-month probation but the check does not require the six-month exception). It checks that a gold article is cited, not that every claim is supported by it.
- Manual validation revealed limitations in both automated scoring approaches. Rule-based scoring can overestimate correctness, while LLM judges can misinterpret answers and provide inaccurate explanations.
- Manual evaluation was conducted by a single reviewer on all 90 development answers. Inter-rater reliability was not assessed, and the 195 held-out answers were evaluated automatically rather than independently human-annotated.
- Development retrieval metrics cover only 11 gold-labelled questions; held-out retrieval metrics cover 47. Small differences between retrieval methods should be interpreted cautiously.
- The generator is a local model; Lithuanian answer quality is limited.
- BM25 uses prefix truncation as a crude stemmer, not a Lithuanian lemmatiser.
- Results depend on the specific Ollama model versions and may vary slightly across hardware.

## Reproducibility

Reproducible locally with Ollama (no external services). Generation uses temperature 0 and a fixed seed (`20261031`), but exact outputs can still differ across hardware and Ollama versions.

## Attribution and AI-tool use

- Libraries: Ollama, `rank_bm25`, NumPy, pandas, matplotlib, requests, tqdm, openpyxl.
- Models, all run locally through Ollama: `bge-m3` (embeddings), `gemma3:12b` (generation; `gemma3:4b` in the earlier run, where it also was the first LLM judge), `qwen2.5:7b` (second LLM judge).
