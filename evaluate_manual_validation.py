import csv
from pathlib import Path
from collections import Counter
from openpyxl import load_workbook

MODEL_FOLDERS = {
    'gemma3-4b': Path('results_gemma3-4b'),
    'gemma3-12b': Path('.'),
}
ROOT = Path('manual_validation')
OUT = ROOT / 'results'
MODELS = ('gemma3-4b', 'gemma3-12b')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def keyed(path):
    rows = read_csv(path)
    result = {(r['id'], r['mode']): r for r in rows}
    if len(rows) != 45 or len(result) != 45:
        raise ValueError(f'Expected 45 unique rows: {path}')
    return result


def save_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(value, allowed, location):
    if str(value).strip() not in {str(x) for x in allowed}:
        raise ValueError(f'Missing or invalid score at {location}: {value!r}')
    return int(value)


def kappa(a, b, labels, weighted=False):
    # Quadratic disagreement weights for ordinal correctness.
    n = len(a)
    ca, cb = Counter(a), Counter(b)
    def weight(x, y):
        return (x-y)**2 / (max(labels)-min(labels))**2 if weighted else int(x != y)
    observed = sum(weight(x,y) for x,y in zip(a,b)) / n
    expected = sum(weight(x,y)*ca[x]*cb[y] for x in labels for y in labels) / n**2
    return round(1-observed/expected, 6) if expected else None


def agreement(rows, human, auto, labels):
    a, b = [r[human] for r in rows], [r[auto] for r in rows]
    return dict(n=len(a), agreement=sum(x==y for x,y in zip(a,b))/len(a),
                kappa=kappa(a,b,labels),
                weighted_kappa=kappa(a,b,labels,True) if len(labels)==3 else None)


def main():
    mapping = read_csv(ROOT / 'answer_mapping.csv')
    if len(mapping)!=90 or len({r['blind_id'] for r in mapping})!=90 or len({(r['generator'],r['id'],r['mode']) for r in mapping})!=90:
        raise ValueError('Expected 90 unique mapped answers')
    wb = load_workbook(ROOT / 'manual_review.xlsx', data_only=True)
    data = {}
    for model in MODELS:
        folder = MODEL_FOLDERS[model]
        answers = keyed(folder / 'answers_dev_results.csv')
        judge = keyed(folder / 'answers_dev_judged_qwen2.5-7b.csv')
        rules = keyed(folder / 'answers_dev_rulescored.csv')
        if answers.keys()!=judge.keys() or answers.keys()!=rules.keys():
            raise ValueError(f'Mismatched CSV keys: {model}')
        for key in answers:
            if answers[key]['model_answer'] != rules[key]['model_answer']:
                raise ValueError(f'Rule scores refer to different answers: {model}, {key}')
        data[model] = answers, judge, rules
    rows = []
    for m in mapping:
        model, key = m['generator'], (m['id'], m['mode'])
        answers, judge, rules = data[model]
        a,j,r = answers[key],judge[key],rules[key]
        ws = wb[m['sheet']]
        hc = score(ws[m['correctness_cell']].value, (0,1,2), m['blind_id']+' correctness')
        hs = score(ws[m['support_cell']].value, (0,1), m['blind_id']+' support')
        rows.append(dict(blind_id=m['blind_id'], generator=model, id=key[0], mode=key[1], category=a['category'],
                         question=a['question'], gold_answer=a['gold_answer'], model_answer=a['model_answer'],
                         human_correctness=hc, human_source_support=hs, human_task_success=int(hc==2 and hs==1),
                         judge_correctness=score(j['correctness'],(0,1,2),key), judge_source_support=score(j['source_support'],(0,1),key),
                         judge_task_success=score(j['task_success'],(0,1),key), scored_by=j['scored_by'],
                         rule_correctness=score(r['rule_correct'],(0,1,2),key), rule_task_success=score(r['rule_success'],(0,1),key),
                         human_notes=ws[m['notes_cell']].value or '', judge_reason=j['reason']))
    OUT.mkdir(parents=True, exist_ok=True)
    save_csv('all_scores.csv',rows)
    metrics = [('human_correctness','judge_correctness',(0,1,2)),('human_source_support','judge_source_support',(0,1)),('human_task_success','judge_task_success',(0,1)),('human_correctness','rule_correctness',(0,1,2)),('human_task_success','rule_task_success',(0,1))]
    groups = [('all',rows)] + [(model,[r for r in rows if r['generator']==model]) for model in MODELS]
    results=[]
    for group, subset in groups:
        for human, auto, labels in metrics:
            results.append(dict(group=group, human_metric=human, automatic_metric=auto, **agreement(subset,human,auto,labels)))
        for method in ('llm','rule'):
            part=[r for r in subset if r['scored_by']==method]
            if part:
                for human,auto,labels in metrics[:3]:
                    results.append(dict(group=f'{group}/{method}',human_metric=human,automatic_metric=auto,**agreement(part,human,auto,labels)))
    save_csv('agreement.csv',results)
    summary=[]
    for model, subset in groups[1:]:
        for dimension in ('overall','mode','category'):
            values=['all'] if dimension=='overall' else sorted({r[dimension] for r in subset})
            for value in values:
                part=subset if dimension=='overall' else [r for r in subset if r[dimension]==value]
                summary.append(dict(generator=model,dimension=dimension,group=value,n=len(part),**{m:sum(r[m] for r in part)/len(part) for m in ('human_correctness','human_source_support','human_task_success')}))
    save_csv('human_model_comparison.csv',summary)
    save_csv('disagreements.csv',[r for r in rows if any(r[h]!=r[a] for h,a,_ in metrics)])
    pairs=[]
    for key in sorted({(r['id'],r['mode']) for r in rows}):
        pair={r['generator']:r for r in rows if (r['id'],r['mode'])==key}
        x,y=(pair[m] for m in MODELS)
        pairs.append(dict(id=key[0],mode=key[1],correctness_4b=x['human_correctness'],correctness_12b=y['human_correctness'],support_4b=x['human_source_support'],support_12b=y['human_source_support'],success_4b=x['human_task_success'],success_12b=y['human_task_success']))
    save_csv('paired_human_scores.csv',pairs)
    print(f'Validated {len(rows)} answers. Results: {OUT}')


if __name__ == '__main__':
    main()
