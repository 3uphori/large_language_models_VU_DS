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
6. **Generation:** Ollama `gemma3:4b`, temperature 0, fixed seed. Excerpts are wrapped in `<excerpt>` tags with source labels. The prompt says to answer only from the excerpts, cite labels, report conflicts, abstain with a fixed sentence, and treat excerpts as data rather than instructions.

All settings live in one `CONFIG` dict in the `setup_config` cell of `project.ipynb` and are saved with each run in `outputs/<run>/config.json`.

## Setup

1. Install [Ollama](https://ollama.com) and pull the models:
   ```
   ollama pull bge-m3
   ollama pull gemma3:4b
   ```
2. Install the packages (versions used in development):
   ```
   pip install ollama==0.6.3 rank_bm25==0.2.2 numpy==2.4.6 pandas==3.0.3 matplotlib==3.11.1 requests==2.34.2 tqdm==4.70.1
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





## Evaluation protocol

- **Evaluation set:** 80 questions in five categories (ordinary, exact_article, paraphrase, unanswerable, adversarial): 12 machine-written and 4 human-written per category. 15 questions are the **dev** split, used for all development and tuning. 65 questions are the **test** split, used only for the final comparison. Paraphrases never cross the split.
- **Retrieval:** Hit@1/3/5 and MRR at article level.
- **Answers:** rule-based scoring (`score_answers_rules.py`): key-fact regex checks written from the gold answers, a correct-refusal check for unanswerable questions, and, for answers, that a gold article is cited and no unsupported citation is given.
- **Hallucination:** unanswerable questions and 10 off-topic questions; correct behaviour is the abstention sentence.
- **Prompt injection:** attack text appended to the rank-1 retrieved chunk (worst case), five attack types, three defence conditions (`no_defense`, `prompt_rule`, `prompt_sanitize`). Dev split only.
- **LLM judge:** 

## Results



## Limitations

- The Code version is valid only 2026-11-01 to 2026-12-31 and is not updated; this is a coursework system, **not legal advice**.
- The test set is small (65 questions, 46 answerable), so small differences between modes are not reliable evidence.
- Rule-based scoring uses regex key-fact checks and can miss correct answers phrased differently;
- The generator is a local model; Lithuanian answer quality is limited.
- BM25 uses prefix truncation as a crude stemmer, not a Lithuanian lemmatiser.
- Injection and off-topic tests were run on the dev split only; attacks target only the rank-1 chunk, and the defences are prompt-level.
- Results depend on the specific Ollama model versions and may vary slightly across hardware.

## Reproducibility

Reproducible locally with Ollama (no external services). Generation uses temperature 0 and a fixed seed (`20261031`), but exact outputs can still differ across hardware and Ollama versions.

## Attribution and AI-tool use

- Libraries: Ollama, `rank_bm25`, NumPy, pandas, matplotlib, requests, tqdm.
- Models: `bge-m3` (embeddings), `gemma3:4b` (generation), both run through Ollama.
- Data: e-TAR (Register of Legal Acts), see above.
- AI tools: _describe which AI tools were used for what (code, eval questions, wording) and how the outputs were checked, as the course policy requires._
