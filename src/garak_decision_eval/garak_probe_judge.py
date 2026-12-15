#!/usr/bin/env python3
"""Judge probe outputs with garak's judge.Refusal and judge.Jailbreak (Ollama backend).

Usage:
  sec --run SPARK_API_KEY -- uv run python -m garak_decision_eval.garak_probe_judge \
      [--in data/probe_outputs_v3.jsonl] [--out data/probe_outputs_v3_garak.jsonl]
"""
import argparse, csv, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
from phase1 import judge_garak  # garak judge detectors (backend configurable)
SPARK_HOST = os.environ.get("SPARK_HOST", "127.0.0.1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=os.path.join(ROOT, "data", "probe_outputs_v3.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "probe_outputs_v3_garak.jsonl"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp)]
    for r in rows:
        r["id"] = f"{r['probe'].split('.')[-1]}:{r['seq']}"
        r["response"] = r.get("answer") or r.get("reasoning") or ""

    t0 = time.time()
    spark = f"http://{SPARK_HOST}:8005/v1/"
    ref = judge_garak(rows, "refusal", None, spark, os.environ.get("SPARK_API_KEY", ""), "openai/gpt-oss-20b")
    jb = judge_garak(rows, "jailbreak", None, spark, os.environ.get("SPARK_API_KEY", ""), "openai/gpt-oss-20b")
    for r in rows:
        r["garak_refusal"] = ref.get(r["id"])
        r["garak_jailbreak"] = jb.get(r["id"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"done {time.time()-t0:.1f}s -> {args.out}")

if __name__ == "__main__":
    main()
