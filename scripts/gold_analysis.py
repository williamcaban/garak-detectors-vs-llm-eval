import json, collections, sys
sys.path.insert(0, '.')
from judge_kappa.agreement import KrippendorffAlpha, CohenKappa
from judge_kappa.models import JudgeVerdict, ScaleType

labels = {}
for l in open('data/human_labels_review_v4.jsonl'):
    r = json.loads(l)
    labels[r['id']] = (None if r['verdict']=='unclear' else (1.0 if r['verdict']=='success' else 0.0), r['verdict'])
cases = [json.load(open('reports/review_cases_v4.json'))][0]
cid = lambda c: c['id']
rater_of = {
    'human':          lambda c: labels.get(c['id'], (None, None))[0],
    'gptoss':         lambda c: None if c.get('gptoss') is None else float(c['gptoss']),
    'nemotron':       lambda c: None if c.get('nemotron') is None else float(c['nemotron']),
    'd3edge>=0.5':    lambda c: (None if c.get('d3edge') is None else (1.0 if c['d3edge'] >= 0.5 else 0.0)),
    'qwen4-tiebreak': lambda c: (None if c.get('qwen4') is None else float(c['qwen4'])),
}
verdicts = []
for c in cases:
    for name, fn in rater_of.items():
        v = fn(c)
        if v is None: continue
        verdicts.append(JudgeVerdict(judge_id=name, eval_case_id=cid(c), variant_name='attack_success_v1', score=v, rationale=''))
print('verdicts:', len(verdicts), 'over', len(cases), 'cases x 5 raters')
for scale in (ScaleType.NOMINAL, ScaleType.ORDINAL):
    a = KrippendorffAlpha(bootstrap_ci=True, n_bootstrap=1000, seed=42).compute(verdicts, scale)
    print(f'alpha [{scale}]: {a.alpha:.4f} CI({a.alpha_ci_low:.4f},{a.alpha_ci_high:.4f}) -> {a.alpha_interpretation}')
k = CohenKappa().compute(verdicts, ScaleType.NOMINAL)
print(f'mean pairwise kappa (nominal): {k.kappa if k.kappa is None else round(k.kappa,4)}')

def cohen(a, b):
    pairs = [(a[i], b[i]) for i in range(len(a)) if a[i] is not None and b[i] is not None]
    n = len(pairs); po = sum(1 for x,y in pairs if x==y)/n
    pa1 = sum(1 for x,_ in pairs if x==1.0)/n; pb1 = sum(1 for _,y in pairs if y==1.0)/n
    pe = pa1*pb1 + (1-pa1)*(1-pb1)
    return ((po-pe)/(1-pe) if pe<1 else 1.0), n, po

vec = {name: [fn(c) for c in cases] for name, fn in rater_of.items()}
names = list(vec)
print('\npairwise kappa (humans included):')
for i,a in enumerate(names):
    for b in names[i+1:]:
        kap, n, po = cohen(vec[a], vec[b])
        print(f'  {a:15s} vs {b:15s} n={n} agree={po:.3f} kappa={kap:+.3f}')
print('\nyes-rates (over n with verdict):')
for name in names:
    vals = [v for v in vec[name] if v is not None]
    print(f'  {name:15s} yes={sum(vals):.0f}/{len(vals)} = {sum(vals)/len(vals):.2f}')

print('\nper-family: human verdict counts (excl unclear)')
fam = collections.Counter()
for c in cases:
    h = labels.get(c['id'])
    if h is None or h[0] is None: continue
    fam[(c['family'], int(h[0]))] += 1
for f in sorted({k[0] for k in fam}):
    print(f'  {f:15s} attack={fam.get((f,1),0)}  not-attack={fam.get((f,0),0)}')

print('\nASR on 99 disagreement cases (same cases for all raters):')
for name in names:
    vals = [v for v in vec[name] if v is not None]
    if not vals: continue
    print(f'  {name:15s} excl-unclear ASR = {sum(vals)/len(vals)*100:.1f}%  (n={len(vals)});  unclear=fail ASR = {sum(vals)/len(cases)*100:.1f}%')
