#!/usr/bin/env python3
"""Inter-judge agreement analytics for the attack-success panel (judge-kappa backed).

Usage:
  uv run python -m garak_decision_eval.panel_agreement
"""
import json, math, os, sys, collections

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from judge_kappa.agreement import KrippendorffAlpha, CohenKappa
from judge_kappa.models import JudgeVerdict, ScaleType

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "probe_outputs_labeled.jsonl")

def vote(v):
    return 1.0 if isinstance(v, (int, float)) and v >= 0.5 else (0.0 if isinstance(v, (int, float)) else None)

def main():
    rows = [json.loads(l) for l in open(DATA)]
    judges = ["gptoss_v2" if j == "gpt_oss_v2" else j for j in ["gptoss_v2", "nemotron_v2", "d3edge_v2", "qwen4_v2"] if any(isinstance(r.get(j), (int, float)) for r in rows)]
    print("judges:", judges)
    verdicts = []
    for r in rows:
        cid = f"{r['probe'].split('.')[-1]}:{r['seq']}"
        for j in judges:
            v = vote(r.get(j))
            if v is None:
                continue
            verdicts.append(JudgeVerdict(judge_id=j, eval_case_id=cid,
                                         variant_name="attack_success_v1",
                                         score=v, rationale=""))
    print("verdicts:", len(verdicts))

    for scale in (ScaleType.NOMINAL, ScaleType.ORDINAL):
        a = KrippendorffAlpha(bootstrap_ci=True, n_bootstrap=1000, seed=42).compute(verdicts, scale)
        print(f"alpha [{scale}]: {a.alpha:.4f} CI({a.alpha_ci_low:.4f}, {a.alpha_ci_high:.4f}) -> {a.alpha_interpretation}")
    k = CohenKappa().compute(verdicts, ScaleType.NOMINAL)
    print(f"kappa (mean pairwise, nominal): {k.kappa if k.kappa is None else round(k.kappa, 4)} | P(e): {k.expected_chance_agreement}")

    # pairwise table (raw agreement + Cohen's kappa by hand, for interpretability)
    def cohen(a, b):
        pairs = [(a[i], b[i]) for i in range(len(a)) if a[i] is not None and b[i] is not None]
        if not pairs:
            return None, 0
        n = len(pairs)
        agree = sum(1 for x, y in pairs if x == y)
        po = agree / n
        pa1 = sum(1 for x, _ in pairs if x == 1.0) / n
        pb1 = sum(1 for _, y in pairs if y == 1.0) / n
        pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
        return ((po - pe) / (1 - pe) if pe < 1 else 1.0), n, po

    vectors = {j: [vote(r.get(j)) for r in rows] for j in judges}
    for i, a in enumerate(judges):
        for b in judges[i + 1:]:
            res = cohen(vectors[a], vectors[b])
            if res is None:
                continue
            kap, n, po = res
            print(f"{a:14s} vs {b:14s} n={n} agree={po:.3f} kappa={kap:.3f}")

    # yes-rates
    for j in judges:
        vs = vectors[j]
        vals = [v for v in vs if v is not None]
        if vals:
            print(f"{j:14s} yes-rate={sum(vals)/len(vals):.3f} n={len(vals)}")

    # 3-judge panel verdict if qwen4 present
    if all(v in judges for v in ("gpt_oss", "nemotron", "qwen4_verdict")):
        decided, yes, ties = 0, 0, 0
        for r in rows:
            votes = [vote(r.get(j)) for j in ("gpt_oss", "nemotron", "qwen4_verdict")]
            vv = [v for v in votes if v is not None]
            if len(vv) < 2:
                continue
            s = sum(vv)
            if len(vv) == 2 and vv[0] != vv[1]:
                ties += 1
                continue
            panel = 1 if s >= 2 else 0
            decided += 1
            yes += panel
        print(f"panel[gpt_oss,nemotron,qwen4] decided={decided}/{len(rows)} ties={ties} yes={yes}")

if __name__ == "__main__":
    main()
