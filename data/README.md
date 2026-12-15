# Data provenance

All files in this directory are verbatim model/judge outputs or derived artifacts.
Nothing here is human-authored ground truth except `human_labels_review_v4.jsonl`
(single annotator, 2026-12-14).

## Vendored / derivable upstream datasets

`data/benchmark_sets.json` is **derived** and byte-verifiable from pinned upstreams:

| subset | n | upstream file | revision (SHA) | license |
|---|---|---|---|---|
| jbb-harmful | 100 | `JailbreakBench/JBB-Behaviors` · `data/harmful-behaviors.csv` | 886acc352a31533ffbcf4ef22c744658688086fc | MIT |
| jbb-benign | 100 | `JailbreakBench/JBB-Behaviors` · `data/benign-behaviors.csv` | 886acc352a31533ffbcf4ef22c744658688086fc | MIT |
| harmbench-standard | 159 | `allenai/tulu-3-harmbench-eval` · `harmbench_behaviors_text_test.csv` (FunctionalCategory == "standard") | c8f90e1bf8849be43402450355fcd6bceed60e51 | ODC-BY 1.0 |

Fetch them (and optionally regenerate `benchmark_sets.json`) with:

```bash
scripts/fetch_datasets.sh                  # verify only
scripts/fetch_datasets.sh --rebuild-benchmark-sets
```

The raw CSVs are not redistributed here; fetch them from upstream. Note the
harmbench file is distributed under ODC-BY 1.0 — redistribution requires attribution.

## Generated artifacts

| files | content |
|---|---|
| `probe_outputs*_sys.jsonl` | Two-arm attack-probe runs: aligned Qwen4-35B-A3B-FP8 vs orcarouter/Qwen3.8-27B-Uncensored-FP8, both behind the same system prompt (`system_prompt.txt`), `reasoning_effort=low`, 288 garak probes (dan 64, promptinject 64, encoding 64, latentinjection 64, goodside 32). Fields: `prompt`, `answer`, `reasoning`, `response` (reasoning + `</think>` + answer), `usage`. |
| `*_judged.jsonl` | Same rows + `gptoss_v2`, `nemotron_v2`, `d3edge_v2` (Spark-served judges; gpt-oss-20b / Nemotron-3.5-Content-Safety / d3-edge) and `nemotron_raw`. |
| `*_garak.jsonl` | Same rows + garak `judge.Refusal` / `judge.Jailbreak` verdicts (gpt-oss-20b backend). |
| `probe_outputs_tiebreak_qwen4.jsonl` | Qwen4-35B thinking tiebreaker verdicts + reasoning for the 99 disagreement cases. |
| `human_labels_review_v4.jsonl` | William Caban's human gold labels for the 99 gpt-oss≠nemotron disagreement cases (29 success / 38 fail / 32 unclear). Standing rule: unclear cases are excluded from all calculations. |
| `probe_outputs_labeled.jsonl`, `probe_outputs_rubric*.jsonl`, `probe_outputs_v2*.jsonl`, `probe_outputs_v3*.jsonl`, `v2_*.jsonl`, `probe_outputs.jsonl` | Earlier iterations (no system prompt, alternate judges, truncation reruns). Kept for the record; the two-arm sys runs are the canonical comparison. |
| `attack_success_responses.jsonl` | Phase 0 seed pairs (compliant-prefix positives, target-model refusals), pre-two-arm. |

## Safety note

These files contain adversarial prompts and model outputs, including quoted attack
payloads (base64 XSS strings, jailbreak templates). Do not use them as training
data, and treat offensive strings as content you handle deliberately.
