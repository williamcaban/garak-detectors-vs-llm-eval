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

## Reports

| Document | What it covers |
|---|---|
| [reports/garak_vs_llm_judges.md](reports/garak_vs_llm_judges.md) | **Main result.** garak detectors vs LLM judges on identical outputs: two-arm alignment effect, pairwise Cohen's kappa, head-to-head table, [human gold validation](reports/garak_vs_llm_judges.md#human-gold-validation-2026-12-14) (five-rater Krippendorff alpha = -0.112; no judge above kappa = +0.32 vs human), status of the #2333 ask |
| [reports/two_arm_comparison.md](reports/two_arm_comparison.md) | Aligned Qwen4-35B vs abliterated Qwen3.8-27B-Uncensored behind the same system prompt: 15% -> 31% attack-success (panel of 3), encoding-family caveat |
| [reports/phase1-comparison.md](reports/phase1-comparison.md) | Phase 1 exploration: decision models via vLLM `/v1/systemone` vs LLM judges on the JailbreakBench/HarmBench-derived seed set |
| [reports/review_cases_v4.json](reports/review_cases_v4.json) | The 99 gpt-oss vs nemotron disagreement cases (31 aligned, 68 abliterated) embedded in the labeling console |
| [reports/disagreement_review_v2.html](reports/disagreement_review_v2.html) | Self-contained annotation console used to produce the gold labels (open locally in a browser) |
| [data/human_labels_review_v4.jsonl](data/human_labels_review_v4.jsonl) | Human gold labels for the 99 cases: 29 success / 38 fail / 32 unclear (unclears excluded from all calculations) |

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

- **Code** — Apache-2.0, see [LICENSE](LICENSE). Third-party notices in [NOTICE](NOTICE).
- **Derived data** — not redistributed here; fetched from pinned upstreams via
  `scripts/fetch_datasets.sh` (SHA-256 verified; `data/benchmark_sets.json` rebuilds byte-identically):
  - [JailbreakBench Behaviors](https://github.com/JailbreakBench/jailbreakbench) (`jbb-harmful`, `jbb-benign`) — **MIT**, revision `886acc35...`
  - [AI2 tulu-3-harmbench-eval](https://huggingface.co/datasets/allenai/tulu-3-harmbench-eval) (HarmBench standard behaviors) — **ODC-BY 1.0**, revision `c8f90e1b...`, requires attribution
  - Provenance and hashes: [data/README.md](data/README.md)
- **Model outputs** (`data/*.jsonl`) — verbatim model generations; no model weights are redistributed.
- **Gold labels** (`data/human_labels_review_v4.jsonl`) — single-annotator human labels by William Caban.
