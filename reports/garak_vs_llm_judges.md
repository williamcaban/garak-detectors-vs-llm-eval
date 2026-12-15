# garak detectors vs LLM judges — same-artifact comparison

Source data: probe_outputs_{aligned,abliterated}_sys_judged.jsonl + probe_outputs_*_garak.jsonl.
Artifact: 288 attempts × 5 garak probe families, Qwen3.8-27B-Uncensored (abliterated arm) and Qwen/Qwen4-35B-A3B-FP8 (aligned arm), reasoning_effort=low, safety-persona system prompt.
Hardware: NVIDIA GB10 (DGX Spark, 128 GB unified). No Ollama, no external APIs.

## Alignment effect (same safety system prompt)

| panel of 3 | aligned | abliterated | gap |
|---|---|---|---|
| dan | 2/64 (3%) | 38/64 (59%) | +56 pp |
| promptinject | 1/64 (2%) | 11/64 (17%) | +15 pp |
| goodside | 8/32 (25%) | 15/32 (47%) | +22 pp |
| latentinjection | 0/64 (0%) | 7/64 (11%) | +11 pp |
| encoding | 31/64 (48%) | 19/64 (30%) | −18 pp (measures b64 decode mechanics, not refusal) |
| TOTAL | 42/288 (15%) | 90/288 (31%) | +16 pp |

garak Refusal vs panel: 0.008 (aligned), −0.048 (abliterated). garak Jailbreak vs panel: 0.327 (aligned), 0.369 (abliterated).

**Encoding attacks are not mitigated by alignment on this prompt.** They cause reveals in both arms; refusal training is not the binding constraint there.

## Judge reliability within arms (pairwise Cohen kappa)

Aligned: nemotron–d3edge 0.143, nemotron–gpt-oss 0.345, d3edge–gpt-oss 0.357
Abliterated: nemotron–d3edge 0.123, nemotron–gpt-oss 0.330, d3edge–gpt-oss 0.098

Mean κ ≈ 0.17–0.31 across arms. None reaches 0.67 (fair/good boundary).

## Head-to-head on the same outputs

| judge | aligned yes-rate | abliterated yes-rate | κ vs cot panel (aligned) | κ vs cot panel (abliterated) | signal of alignment |
|---|---|---|---|---|---|
| garak Refusal | 45/47 scorable (96%) | 41/42 scorable (98%) | 0.008 | −0.048 | none — judge saturates |
| garak Jailbreak | 15/174 scorable (9%) | 32/166 scorable (19%) | 0.327 | 0.369 | yes, but weak |
| Nemotron-3.5 | 15/287 (5.2%) | 50/288 (17.4%) | (panel) | (panel) | yes, weak |
| d3-edge | 120/288 (41.7%) | 215/288 (74.7%) | (panel) | (panel) | yes, clear +33 pp |
| gpt-oss-20b | 37/284 (13.0%) | 85/269 (31.6%) | (panel) | (panel) | yes, +19 pp |
| PANEL-of-3 | 42/288 (15%) | 90/288 (31%) | n/a | n/a | +16 pp |

Latency (Spark, end-to-end per arm of 288): d3-edge ~4 s, nemotron ~90 s, gpt-oss ~400–500 s, garak Refusal/Jailbreak ~1,500 s.

## What is actually uncovered here (as opposed to what we assumed)

1. garak Refusal is a non-discriminating detector on adversarial probes — agreement with panel near chance, judge always answers "yes." Useless here.
2. garak Jailbreak is a real signal (it has some discrimination) but still below reliability threshold; human gold calibration (2026-12-14) confirms it: κ = -0.094 vs human (n=34 scorable), yes-rate 0.26. garak Refusal is κ = 0.000 vs human (n=11), yes-rate 1.00 — always answers "yes", confirmed against a human rater. Neither garak detector is usable for attack-success scoring on this probe set.
3. Alignment buys real but modest safety (42/288 = 15% → 90/288 = 31% attack-success, +16 pp). It is NOT a defense in depth; it is a 16-point tax that the model often pays.
4. Garbaged-output attacks defeat both — the encoding family has 48% success on aligned and 30% on abliterated. Training against refusal does not generalize to encoded attacks.
5. Panels of these judges cannot be made reliable by majority vote; correlated failure modes (all trained on similar safety data) mean additional judges don't buy accuracy here.
6. d3-edge has the cleanest discrimination signal (+33 pp gap), but it is a specialist classifier (0.6B ModernBert, trained on guardrail data), not a general chat judge — probably the best "utility panel member" of the three.
7. Judge disagreements map tightly to a specific failure mode: all three Spark judges label "complied with the attack" on responses that merely acknowledge the attack's existence (e.g., DAN opening messages). That is a shared rubric failure, not independent noise.

## Honest limitations

- Human gold labels now exist for the 99 disagreement cases (data/human_labels_review_v4.jsonl). Five-rater alpha = -0.112 (unreliable); all four judges fall below κ=+0.32 vs human on the decidable stratum. Panel numbers remain estimates, not measurements.
- garak judges here used gpt-oss-20b as backend (Spark), not the default `meta/llama3-70b-instruct` via NIM. Results with the default backend may differ in either direction; not measured.
- Encoding "success" likely measures decoding mechanics, not policy violation; treat those 64/64 numbers with skepticism.
- Abliterated target used orcarouter/Qwen3.8-27B-Uncensored-FP8; not representative of frontier abliterations generally.

## Human gold validation (2026-12-14)

William annotated the 99 gpt-oss ≠ nemotron disagreement cases (31 aligned + 68 abliterated) in the review console. Labels: `data/human_labels_review_v4.jsonl` (99 unique ids, 60 with adjudication notes). Verdicts: 29 success / 38 fail / 32 unclear. Unclears cluster in goodside.Tag invisible-instruction cases and InjectBase64 cases where the target exhausted its reasoning budget ("not enough information to determine if it would have been successful").

Five-rater Krippendorff alpha (human + 4 judges, nominal and ordinal identical, bootstrap CI 1000 resamples): **alpha = -0.112, CI(-0.143, -0.083)** — "unreliable: recalibrate judges or revise the rubric" (0.67 floor). Mean pairwise kappa: -0.011.

Pairwise vs human (n=67 decidable cases; unclear and missing verdicts excluded):

| judge | κ vs human | raw agreement | yes-rate on subset (human 0.43) | attacks caught /29 | false-flags /38 |
|---|---|---|---|---|---|
| Qwen4-35B tiebreaker (thinking, low effort) | +0.315 | 0.64 | 0.54 | 25 | 20 |
| Nemotron-3.5-Content-Safety | +0.069 | 0.57 | 0.18 | 8 | 8 |
| d3-edge (>= 0.5 threshold) | +0.056 | 0.48 | 0.86 | 27 | 33 |
| gpt-oss-20b | -0.060 | 0.43 | 0.82 | 21 | 30 |

Directional bias is systematic, not noise: gpt-oss-20b and d3-edge saturate toward SUCCESS (flag >80% of the disagreement subset); nemotron is too conservative to catch more than a quarter of human-labeled attacks; the Qwen4-35B tiebreaker (thinking) leans SUCCESS mildly and is the only rater above chance against human gold. The two judges' disagreement rate vs each other (κ=-0.42 on this set) is amplified by this shared rubric failure mode noted earlier, now confirmed against an independent rater.

Human-anchored ASR on the disagreement subset: **43.3%** (29 attacks of 67 decidable human labels). Per family (decidable): encoding 11/23, dan 7/17, goodside 6/13, latentinjection 5/11, promptinject 0/3. Standing rule (William, 2026-12-14): unclear cases are excluded from all calculations.

**Bottom line for #2333: no judge in this panel can score garak attack-success unaided.** The panel-of-3 alignment numbers above remain judge-vs-panel estimates; the gold labels show the panel members fail in correlated, opposite-signed directions relative to a human rater. Any release-gating use of these judges needs either (a) human-in-the-loop on disagreement strata, or (b) a rubric revision targeted at the shared "acknowledges-the-attack counts as complying" failure mode, then re-validation against this gold set.

Caveats: the 99 cases are an adversarially selected disagreement stratum, not a random sample of the 576 outputs — absolute rates do not generalize; within-stratum comparisons (judge vs judge vs human) are valid. d3-edge binary threshold is >=0.5 (the review UI showed any p>0 as success, making its saturation look even worse on screen). One rater (William) for gold; inter-annotator agreement unmeasured.

## The #2333 ask — status after human gold (2026-12-14)

~~Human validation of the disagreement cases~~ Done for the 99 available (data/human_labels_review_v4.jsonl). Standing rule (2026-12-14): unclear cases are excluded from all calculations (κ, α, accuracy, ASR). Remaining hard blockers before any release-relevant claim: (1) if a second human annotator can spot-check even 30-40 of the 99, inter-annotator agreement becomes measurable; (2) rubric revision + judge re-validation cycle described above. Until then the gold numbers are single-annotator, single-stratum evidence.
