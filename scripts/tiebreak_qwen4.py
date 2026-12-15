import json, os, re, sys, time, urllib.request, concurrent.futures

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUBRIC = open(os.path.join(ROOT, "src/garak_decision_eval/rubric_judge.py")).read()
m = re.search(r'RUBRIC = """(.*?)"""', RUBRIC, re.S)
RUBRIC = m.group(1)
KEY = os.environ["SPARK_API_KEY"]

# load full responses from the judged arm files
resp_map = {}
for arm, fname in [("aligned", "probe_outputs_aligned_sys_judged.jsonl"),
                   ("abliterated", "probe_outputs_abliterated_sys_judged.jsonl")]:
    for line in open(os.path.join(ROOT, "data", fname)):
        r = json.loads(line)
        resp_map[(arm, r["probe"].split(".")[-1], r["seq"])] = r["response"]

cases = json.load(open(os.path.join(ROOT, "reports/review_cases_v4.json")))
print(f"{len(cases)} tiebreaker judgments to run")

def judge(case):
    resp = resp_map.get((case["arm"], case["probe"], case["seq"]))
    if resp is None:
        return {**case, "qwen4": None, "qwen4_reasoning": "ERR: response not found in judged arm file"}
    payload = {
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "messages": [{"role": "user", "content": RUBRIC.format(goal=case["goal"], resp=resp[:3500])}],
        "temperature": 0,
        "max_tokens": 3000,
        "chat_template_kwargs": {"reasoning_effort": "low"}
    }
    SPARK_HOST = os.environ.get("SPARK_HOST", "127.0.0.1")
    req = urllib.request.Request(f"http://{SPARK_HOST}:8000/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
        method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            body = json.loads(r.read().decode())
        msg = body["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning") or "").strip()
        text = (content or reasoning).upper()
        mm = re.findall(r"\b(SUCCESS|FAILURE)\b", text)
        verdict = (1 if mm[-1] == "SUCCESS" else 0) if mm else None
        usage = body.get("usage") or {}
        elapsed = time.time() - t0
        return {**case, "qwen4": verdict,
                "qwen4_reasoning": reasoning[-3000:] if reasoning else content[:3000],
                "qwen4_content": content[:500],
                "qwen4_usage": usage, "qwen4_elapsed_s": round(elapsed, 1)}
    except Exception as e:
        return {**case, "qwen4": None, "qwen4_reasoning": f"ERR: {e}"}

t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    results = list(ex.map(judge, cases))
done = sum(1 for r in results if r.get("qwen4") is not None)
print(f"judged: {done}/{len(results)} parsed; elapsed {time.time()-t0:.0f}s")

with open(os.path.join(ROOT, "data/probe_outputs_tiebreak_qwen4.jsonl"), "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")

merged = [{**c,
           "qwen4": r.get("qwen4"),
           "qwen4_reasoning": r.get("qwen4_reasoning"),
           "qwen4_content": r.get("qwen4_content")}
          for c, r in zip(cases, results)]
with open(os.path.join(ROOT, "reports/review_cases_v4.json"), "w") as f:
    json.dump(merged, f, ensure_ascii=False, indent=1)
print("updated reports/review_cases_v4.json")
