"""Compare DEV generator configurations using saved CSVs; no model calls."""
from pathlib import Path
import json
import argparse
import pandas as pd
import matplotlib.pyplot as plt

KEY = ['id', 'mode']
FILES = ['answers_dev_results.csv', 'answers_dev_judged_qwen2.5-7b.csv', 'answers_dev_rulescored.csv']

def load(folder):
    a, j, r = [pd.read_csv(folder / f) for f in FILES]
    for d in (a, j, r):
        if len(d) != 45 or d.duplicated(KEY).any():
            raise ValueError(f'{folder}: expected 45 unique id/mode pairs')
        if set(map(tuple, d[KEY].values)) != set(map(tuple, a[KEY].values)):
            raise ValueError(f'{folder}: mismatched evaluation cases')
    check = a.merge(r, on=KEY, suffixes=('_raw', '_rule'), validate='one_to_one')
    if not check.model_answer_raw.equals(check.model_answer_rule):
        raise ValueError(f'{folder}: rule scores refer to different answers')
    d = a.merge(j, on=KEY, validate='one_to_one').merge(r[KEY+['expect','rule_correct','rule_success']], on=KEY, validate='one_to_one')
    d['abstained'] = d.abstained.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    if d.abstained.isna().any(): raise ValueError('Invalid abstention values')
    d['has_citations'] = d.citations.map(lambda x: bool(json.loads(x)))
    d['citations_valid'] = d.unsupported_citations.map(lambda x: not bool(json.loads(x)))
    d['correct_abstention'] = d.abstained.where(d.expect.eq('refuse'))
    d['over_refusal'] = d.abstained.where(d.expect.eq('answer'))
    d['total_tokens'] = d.prompt_tokens + d.output_tokens
    return d

METRICS = ['correctness','source_support','task_success','rule_correct','rule_success','abstained','correct_abstention','over_refusal','has_citations','citations_valid','latency_total_s','prompt_tokens','output_tokens','total_tokens']

def summarize(d, groups):
    g = d.groupby(groups, dropna=False)
    out = g[METRICS].mean().join(g.size().rename('n'))
    for m in ['task_success','rule_success','correct_abstention','over_refusal','source_support']:
        out[m+'_count'] = g[m].sum()
        out[m+'_denominator'] = g[m].count()
    return out.reset_index()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, default=Path('model_comparison/gemma3-4b'))
    p.add_argument('--variant', type=Path, default=Path('model_comparison/gemma3-12b'))
    p.add_argument('--out', type=Path, default=Path('model_comparison/comparison_results'))
    args = p.parse_args()
    a,b = load(args.baseline),load(args.variant)
    paired = a.merge(b,on=KEY,suffixes=('_4b','_12b'),validate='one_to_one')
    if len(paired)!=45: raise ValueError('Models evaluated on different cases')
    for c in ['question','gold_answer','category','expect','retrieved_articles']:
        if not paired[c+'_4b'].equals(paired[c+'_12b']):
            raise ValueError(f'Configurations differ in {c}; inspect before comparing')
    args.out.mkdir(parents=True,exist_ok=True)
    d = pd.concat([a.assign(model='Gemma3:4b'),b.assign(model='Gemma3:12b')],ignore_index=True)
    for name,groups in [('overall',[]),('by_retrieval',['mode']),('by_category',['category']),('by_retrieval_category',['mode','category'])]:
        s = summarize(d,groups+['model'])
        s.to_csv(args.out/f'{name}.csv',index=False)
        idx=groups or ['scope']
        if not groups: s=s.assign(scope='overall')
        w=s.pivot(index=idx,columns='model',values=METRICS)
        delta=w.xs('Gemma3:12b',axis=1,level=1)-w.xs('Gemma3:4b',axis=1,level=1)
        delta.to_csv(args.out/f'{name}_difference.csv')
    paired['task_success_change']=paired.task_success_12b-paired.task_success_4b
    paired.to_csv(args.out/'paired_answers.csv',index=False)
    s=summarize(d,['mode','model'])
    for metric in ['task_success','rule_success','correctness','source_support','latency_total_s','total_tokens','over_refusal','correct_abstention']:
        ax=s.pivot(index='mode',columns='model',values=metric).plot.bar(rot=0,figsize=(7,4))
        ax.set_ylabel(metric.replace('_',' ')); ax.set_xlabel('Retrieval method')
        if metric in ['task_success','rule_success','source_support','over_refusal','correct_abstention']: ax.set_ylim(0,1)
        ax.figure.tight_layout(); ax.figure.savefig(args.out/f'{metric}.png',dpi=180); plt.close(ax.figure)
    print(summarize(d,['model'])[['model','n']+METRICS].round(3).to_string(index=False))
    print(f'\nSaved comparison to {args.out}')
    print('Verify model provenance and judge configuration separately; CSV keys cannot prove them.')

if __name__ == '__main__':
    main()
