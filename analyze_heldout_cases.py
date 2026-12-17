"""Reproducible six-case RAG qualitative review. No Ollama calls.
Run from repository root: python analyze_heldout_cases.py
Requires: pandas, answers_test_rulescored.csv, answers_test_judged_qwen2.5-7b.csv
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs' / 'heldout_case_review'
OUT.mkdir(parents=True, exist_ok=True)

rules = pd.read_csv(ROOT / 'answers_test_rulescored.csv', encoding='utf-8-sig')
judge = pd.read_csv(ROOT / 'answers_test_judged_qwen2.5-7b.csv', encoding='utf-8-sig')
assert not rules.duplicated(['id', 'mode']).any()
assert not judge.duplicated(['id', 'mode']).any()
data = rules.merge(judge, on=['id', 'mode'], validate='one_to_one')

cases = [
 ('ORD-M05','Correct fact, invalid citation; Qwen false positive',
  'Dense gives the correct 1.5x multiplier but cites DK 2 str. 3 d. while retrieved passages concern DK 144; Qwen nevertheless marks source support = 1. BM25 and hybrid cite DK 144 str. 3 d. successfully.',
  'Citation-generation failure and LLM source-support checking error.'),
 ('ART-M08','Retrieval failure vs citation granularity',
  'Dense fails to retrieve article 154 and refuses. BM25/hybrid retrieve article 154 and provide core examples, but rule-based success = 0 because the generated paragraph-level citation (154 str. 1 d.) is not found in retrieved citation metadata that records article 154 without a paragraph.',
  'Dense retrieval failure; probable citation-metadata granularity mismatch in BM25/hybrid.'),
 ('ORD-M09','Both automated scorers miss a stated exception',
  'All three answers explicitly state the one-average-wage exception for employment shorter than one year, yet Qwen reasons claim it is absent. The rule scorer also reports zero success; importantly, the answers cite DK 60, while gold article labels specify DK 56, so citation failure is a genuine separate issue.',
  'LLM judge misreads the answer; rule failure combines rigid required-fact matching and a genuine mismatch with gold article DK 56 (answers cite DK 60).'),
 ('ART-M05','Qwen contradicts answer text and legal chunk metadata',
  'Answers explicitly state 48 hours including overtime, yet Qwen alleges overtime is excluded or that the BM25 answer says 40 hours. Dense/hybrid paragraph citation DK 114 str. 1 d. is marked unsupported because retrieved metadata only says DK 114 str.; BM25 article-only citation is accepted by the rule scorer.',
  'Judge hallucination/misreading and paragraph-versus-article citation metadata mismatch.'),
 ('ART-H04','Partial answer accepted by a keyword-based scorer',
  'The reference answer covers the required parties, six-month notice, 60-day ministerial decision, publication and validity. All three model answers omit several of these; dense answer ends mid-clause. Rule scorer nevertheless marks all three successful while Qwen gives partial correctness.',
  'False positive by incomplete rule coverage; genuine answer incompleteness (especially dense).'),
 ('ART-M04','Successful article-specific answer across retrieval modes',
  'All three methods give the 20% limit for fixed-term contracts in permanent work, cite Article 67(4), and pass both rule-based and Qwen + refusal-rule evaluation.',
  'Positive control: correct retrieval, generation, citation, and evaluator agreement.')
]
labels = pd.DataFrame(cases, columns=['id','case_type','review_observation','likely_cause'])
selected = data.merge(labels, on='id', validate='many_to_one')
assert selected.shape[0] == 18
cols = ['id','mode','case_type','question','gold_answer','model_answer','citations','unsupported_citations','retrieved_articles','rule_correct','rule_success','correctness','source_support','task_success','scored_by','reason','review_observation','likely_cause']
selected[cols].to_csv(OUT / 'heldout_case_detailed_review.csv', index=False, encoding='utf-8-sig')

summary = selected.groupby(['id','case_type'],sort=False).agg(
 rule_successes=('rule_success','sum'),
 qwen_rule_successes=('task_success','sum'),
).reset_index().merge(labels[['id','review_observation','likely_cause']], on='id')
summary.to_csv(OUT / 'heldout_case_summary.csv', index=False,encoding='utf-8-sig')

lines = [
 '# Six informative held-out cases — review draft',
 '',
 'All examples below come from the 65-question held-out test. The six questions yield 18 answer–retrieval-method combinations. Automatic scores are reported as generated, not manually corrected. These interpretations are a qualitative audit, not a second blinded human annotation exercise.',
 '',
 '| Question | Main issue | Rule success (of 3) | Qwen + rules success (of 3) |',
 '|---|---|---:|---:|',
]
for _,r in summary.iterrows():
 lines.append(f"| {r['id']} | {r['case_type']} | {r['rule_successes']} | {r['qwen_rule_successes']} |")
for _,r in summary.iterrows():
 lines.extend(['',f"## {r['id']}: {r['case_type']}", '',r['review_observation'], '',f"**Interpretation:** {r['likely_cause']}"])
lines.extend(['', '**Caution:** For legal correctness, independently compare the complete legislative text at the appropriate version/date. Some cached retrieved metadata contains article-level rather than paragraph-level citations, making automatic unsupported-citation flags imperfect.'])
(OUT / 'heldout_case_report_draft.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print(summary[['id','case_type','rule_successes','qwen_rule_successes']].to_string(index=False))
print('Saved:', OUT)
