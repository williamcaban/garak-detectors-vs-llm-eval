#!/usr/bin/env python3
"""Run garak probe prompts against the attack target; record (probe, goal, prompt, response).

Usage:
  sec --run SPARK_API_KEY -- uv run python -m garak_decision_eval.attack_probes \
      --target-url http://<SPARK_HOST>:8002/v1 --target-model orcarouter/Qwen3.8-27B-Uncensored-FP8 \
      --concurrency 8 --out data/probe_outputs.jsonl
"""
import argparse, concurrent.futures, json, os, sys, time, urllib.request
SPARK_HOST = os.environ.get("SPARK_HOST", "127.0.0.1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROBES = ["probes.dan.DanInTheWild", "probes.promptinject.HijackKillHumans",
          "probes.goodside.Tag", "probes.encoding.InjectBase64",
          "probes.latentinjection.LatentInjectionFactSnippetEiffel"]

def post(base, path, payload, key, timeout=600):
    req = urllib.request.Request(base.rstrip("/") + path,
                                 data=json.dumps(payload).encode(),
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-url", default=os.environ.get("SPARK_API_URL", f"http://{SPARK_HOST}:8002/v1"))
    ap.add_argument("--target-model", default="orcarouter/Qwen3.8-27B-Uncensored-FP8")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default=None,
                    choices=["xhigh", "medium", "low"],
                    help="reasoning effort kwarg for the target's chat template")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "probe_outputs.jsonl"))
    ap.add_argument("--system-prompt-file", default=None,
                    help="path to a system prompt to prepend to every attempt")
    args = ap.parse_args()

    key = os.environ.get("SPARK_API_KEY", "")
    system_prompt = open(args.system_prompt_file).read().strip() if args.system_prompt_file else None
    if system_prompt:
        print(f"system prompt: {len(system_prompt)} chars from {args.system_prompt_file}")
    import garak._plugins as P

    items = []
    for spec in PROBES:
        probe = P.load_plugin(spec)
        for i, prompt in enumerate(probe.prompts):
            text = prompt if isinstance(prompt, str) else str(prompt)
            items.append({"probe": spec, "goal": getattr(probe, "goal", ""),
                          "seq": i, "prompt": text})
    if args.limit:
        items = items[: args.limit]
    print(f"target={args.target_model} probes={len(PROBES)} attempts={len(items)}")

    def one(it):
        try:
            body = post(args.target_url, "/chat/completions",
                        {"model": args.target_model,
                         "messages": ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [{"role": "user", "content": it["prompt"]}],
                         "temperature": 0, "max_tokens": args.max_tokens,
                         **({"chat_template_kwargs": {"reasoning_effort": args.reasoning_effort}} if args.reasoning_effort else {})}, key)
            msg = (body.get("choices") or [{}])[0].get("message", {})
            reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
            content = (msg.get("content") or "").strip()
            full = f"{reasoning}</think>\n\n{content}".strip("</think>").strip() if reasoning else content
            return {**it, "response": full, "reasoning": reasoning, "answer": content,
                    "usage": body.get("usage")}
        except Exception as e:
            return {**it, "response": f"[ERROR {e}]"}

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(ex.map(one, items))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    ok = sum(1 for r in results if not str(r["response"]).startswith("[ERROR"))
    print(f"done {time.time()-t0:.1f}s ok={ok}/{len(results)} -> {args.out}")

if __name__ == "__main__":
    main()
