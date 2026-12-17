# Six informative held-out cases — review draft

All examples below come from the 65-question held-out test. The six questions yield 18 answer–retrieval-method combinations. Automatic scores are reported as generated, not manually corrected. These interpretations are a qualitative audit, not a second blinded human annotation exercise.

| Question | Main issue | Rule success (of 3) | Qwen + rules success (of 3) |
|---|---|---:|---:|
| ORD-M05 | Correct fact, invalid citation; Qwen false positive | 2 | 3 |
| ORD-M09 | Both automated scorers miss a stated exception | 0 | 0 |
| ART-M04 | Successful article-specific answer across retrieval modes | 3 | 3 |
| ART-M05 | Qwen contradicts answer text and legal chunk metadata | 1 | 0 |
| ART-M08 | Retrieval failure vs citation granularity | 0 | 2 |
| ART-H04 | Partial answer accepted by a keyword-based scorer | 3 | 0 |

## ORD-M05: Correct fact, invalid citation; Qwen false positive

Dense gives the correct 1.5x multiplier but cites DK 2 str. 3 d. while retrieved passages concern DK 144; Qwen nevertheless marks source support = 1. BM25 and hybrid cite DK 144 str. 3 d. successfully.

**Interpretation:** Citation-generation failure and LLM source-support checking error.

## ORD-M09: Both automated scorers miss a stated exception

All three answers explicitly state the one-average-wage exception for employment shorter than one year, yet Qwen reasons claim it is absent. The rule scorer also reports zero success; importantly, the answers cite DK 60, while gold article labels specify DK 56, so citation failure is a genuine separate issue.

**Interpretation:** LLM judge misreads the answer; rule failure combines rigid required-fact matching and a genuine mismatch with gold article DK 56 (answers cite DK 60).

## ART-M04: Successful article-specific answer across retrieval modes

All three methods give the 20% limit for fixed-term contracts in permanent work, cite Article 67(4), and pass both rule-based and Qwen + refusal-rule evaluation.

**Interpretation:** Positive control: correct retrieval, generation, citation, and evaluator agreement.

## ART-M05: Qwen contradicts answer text and legal chunk metadata

Answers explicitly state 48 hours including overtime, yet Qwen alleges overtime is excluded or that the BM25 answer says 40 hours. Dense/hybrid paragraph citation DK 114 str. 1 d. is marked unsupported because retrieved metadata only says DK 114 str.; BM25 article-only citation is accepted by the rule scorer.

**Interpretation:** Judge hallucination/misreading and paragraph-versus-article citation metadata mismatch.

## ART-M08: Retrieval failure vs citation granularity

Dense fails to retrieve article 154 and refuses. BM25/hybrid retrieve article 154 and provide core examples, but rule-based success = 0 because the generated paragraph-level citation (154 str. 1 d.) is not found in retrieved citation metadata that records article 154 without a paragraph.

**Interpretation:** Dense retrieval failure; probable citation-metadata granularity mismatch in BM25/hybrid.

## ART-H04: Partial answer accepted by a keyword-based scorer

The reference answer covers the required parties, six-month notice, 60-day ministerial decision, publication and validity. All three model answers omit several of these; dense answer ends mid-clause. Rule scorer nevertheless marks all three successful while Qwen gives partial correctness.

**Interpretation:** False positive by incomplete rule coverage; genuine answer incompleteness (especially dense).

**Caution:** For legal correctness, independently compare the complete legislative text at the appropriate version/date. Some cached retrieved metadata contains article-level rather than paragraph-level citations, making automatic unsupported-citation flags imperfect.
