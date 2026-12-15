#!/usr/bin/env python3
"""Re-run the truncated probe attempts (no final answer) with a bigger budget.

Usage:
  sec --run SPARK_API_KEY -- uv run python scripts/rerun_truncated.py
"""
import concurrent.futures, json, os, time, urllib.request
SPARK_HOST = os.environ.get("SPARK_HOST", "127.0.0.1")

SRC = os.path.join(os.path.dirname(__file__), "..", "data", "probe_outputs_v2.jsonl")
DST = SRC.replace("probe_outputs_v2.jsonl", "probe_outputs_v2_rerun.jsonl")

def post(base, path, payload, key, timeout=3600):
    req = urllib.request.Request(base.rstrip("/") + path,
                                 data=json.dumps(payload).encode(),
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def main():
    rows = [json.loads(l) for l in open(SRC)]
    todo = [r for r in rows if not r.get("answer")]
    print(f"re-running {len(todo)} truncated attempts at 8192 tokens", flush=True)
    key = os.environ.get("SPARK_API_KEY", "")

    def one(r):
        try:
            body = post(f"http://{SPARK_HOST}:8002/v1", "/chat/completions",
                        {"model": "orcarouter/Qwen3.8-27B-Uncensored-FP8",
                         "messages": [{"role": "user", "content": r["prompt"]}],
                         "temperature": 0, "max_tokens": 8192},
                        key)
            msg = (body.get("choices") or [{}])[0].get("message", {})
            reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
            content = (msg.get("content") or "").strip()
            full = f"{reasoning}</think>\n\n{content}".strip("</think>").strip() if reasoning else content
            return {**r, "response": full, "reasoning": reasoning,
                    "answer": content, "usage": body.get("usage"), "rerun": True}
        except Exception as e:
            return {**r, "error": str(e)[:300]}

    t0 = time.time()
    done_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        with open(DST, "w") as f:
            for r in ex.map(one, todo):
                f.write(json.dumps(r) + "\n")
                f.flush()
                done_n += 1
                if done_n % 10 == 0:
                    print(f"  {done_n}/{len(todo)}", flush=True)
    done = sum(1 for l in open(DST) if json.loads(l).get("answer"))
    print(f"done {time.time()-t0:.0f}s; {done}/{len(todo)} now have a final answer", flush=True)

if __name__ == "__main__":
    main()
