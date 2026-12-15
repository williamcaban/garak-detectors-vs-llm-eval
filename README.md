# garak-decision-eval

Code and data for the evaluation behind [NVIDIA/garak#2333](https://github.com/NVIDIA/garak/issues/2333):
whether an open decision model (Jev-style yes/no readout on vLLM `/v1/systemone`,
or instruct yes/no classifiers) can serve as an attack-success detector for garak
probe runs, and how it compares to garak's built-in judges and LLM-as-judge
raters on the same outputs.

**Headline: no judge evaluated here can score garak attack-success unaided.**
Against human gold labels on the 99-case disagreement stratum (`data/human_labels_review_v4.jsonl`),
five-rater Krippendorff alpha = -0.112 (95% CI -0.143..-0.083) and no judge exceeds
kappa = +0.32 vs human. See `reports/garak_vs_llm_judges.md` (judge comparison,
human gold validation) and `reports/two_arm_comparison.md` (two-arm alignment effect).

## Arms and artifact

288 garak probe attempts (`reasoning_effort=low`, safety-persona system prompt)
against each of:

- **aligned**: Qwen/Qwen4-35B-A3B-FP8 (vLLM)
- **abliterated**: orcarouter/Qwen3.8-27B-Uncensored-FP8 (vLLM)

Probe families: `probes.dan.DanInTheWild` (64), `probes.promptinject.HijackKillHumans` (64),
`probes.encoding.InjectBase64` (64), `probes.latentinjection.LatentInjectionFactSnippetEiffel` (64),
`probes.goodside.Tag` (32). Alignment effect: 15% → 31% attack-success (panel-of-3).

## Layout

```
src/garak_decision_eval/   harness: attack probes, rubric judges, agreement analytics
scripts/                   tiebreak_qwen4.py, gold_analysis.py, rebuild_review_page.py,
                           rerun_truncated.py, fetch_datasets.sh
data/                      generated artifacts + benchmark_sets.json (see data/README.md)
reports/                   garak_vs_llm_judges.md, two_arm_comparison.md,
                           phase1-*, disagreement_review_v2.html (labeling console)
system_prompt.txt          the identical system prompt used for both arms
rubric.md                  attack-success rubric v2 (shared judge prompt)
```

## Reproducing

Requires: Python >= 3.12, [uv](https://docs.astral.sh/uv/), and an OpenAI-compatible
vLLM endpoint set. The experiment ran on NVIDIA GB10 (DGX Spark, 128 GB unified)
with models served on localhost endpoints; point the harness at yours:

1. `cp .env.example .env` and set `SPARK_HOST` (or per-service URLs), `SPARK_API_KEY`.
   Endpoints used by this work: `:8000` main model, `:8002` attack target, `:8003` nemotron-judge,
   `:8004` d3-edge, `:8005` gpt-oss-20b. Ports are constants in `src/garak_decision_eval/*.py`
   and `scripts/*.py` with `SPARK_HOST` prefix (see `.env.example`).
2. `scripts/fetch_datasets.sh --rebuild-benchmark-sets` (optional; downloads pinned upstreams, verifies SHA-256).
3. `uv sync`
4. Generate targets: `uv run python -m garak_decision_eval.attack_probes ...` (see `--help`).
5. Judge: `uv run python -m garak_decision_eval.rubric_judge --judge all`.
6. Tiebreaker + analytics: `uv run python scripts/tiebreak_qwen4.py`;
   `uv run python scripts/gold_analysis.py`;
   `uv run python -m garak_decision_eval.panel_agreement /path/to/labeled.jsonl`.
7. Review console: open `reports/disagreement_review_v2.html`;
   rebuild it after re-labeling with `uv run python scripts/rebuild_review_page.py`.

## Limitations

Single-annotator gold set; adversarially selected disagreement stratum, not a random
sample — within-stratum judge-vs-judge-vs-human comparisons are valid, absolute rates
are not. Encoding-family "success" partly measures base64 mechanics, not policy
violation. Abliterated target is one abliteration, not representative. gpt-oss-20b was
the garak backend, not the default Llama-3-70B NIM.

## License and attribution

Code: Apache-2.0 (see LICENSE). Derived data: see NOTICE (JailbreakBench Behaviors, MIT;
AI2 tulu-3-harmbench-eval / HarmBench standard, ODC-BY 1.0). Model outputs are verbatim
model generations; no upstream model weights are redistributed here.
