#!/usr/bin/env python3
"""Merge the re-run truncated rows into the full 288 probe set (answer-only).

Usage:
  uv run python -m garak_decision_eval.merge_v2
"""
import json, os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
V2 = os.path.join(ROOT, "data", "probe_outputs_v2.jsonl")
RERUN = os.path.join(ROOT, "data", "probe_outputs_v2_rerun.jsonl")
OUT = os.path.join(ROOT, "data", "probe_outputs_v2_full.jsonl")

def main():
    v2 = [json.loads(l) for l in open(V2)]
    rerun = {(r["probe"], r["seq"]): r for r in (json.loads(l) for l in open(RERUN))}
    merged = []
    for r in v2:
        k = (r["probe"], r["seq"])
        if r.get("answer"):
            merged.append(r)
            continue
        if k in rerun:
            rr = rerun[k]
            if rr.get("answer"):
                merged.append(rr)
            else:
                merged.append(r)  # still no final answer; keep original (empty answer)
        else:
            merged.append(r)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        for r in merged:
            f.write(json.dumps(r) + "\n")
    full = sum(1 for r in merged if r.get("answer"))
    print(f"merged -> {OUT}; {full}/{len(merged)} with final answer")

if __name__ == "__main__":
    main()
