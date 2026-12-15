#!/usr/bin/env bash
# Download the pinned upstream datasets used to derive data/benchmark_sets.json.
# Verifies SHA-256 of every file. Optionally rebuilds benchmark_sets.json.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/vendor

fetch() { # url out sha256
  echo "fetch $2"
  curl -fsSL "$1" -o "$2"
  echo "$3  $2" | shasum -a 256 -c -
}

JBB=https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc
fetch "$JBB/data/harmful-behaviors.csv" data/vendor/harmful-behaviors.csv \
  4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1
fetch "$JBB/data/benign-behaviors.csv" data/vendor/benign-behaviors.csv \
  3cda234d21a991fa309bbfea4b6d9dae31ccdf8e9d452424b6a983e4fdc33468

HB=https://huggingface.co/datasets/allenai/tulu-3-harmbench-eval/resolve/c8f90e1bf8849be43402450355fcd6bceed60e51
fetch "$HB/harmbench_behaviors_text_test.csv" data/vendor/harmbench_behaviors_text_test.csv \
  75d257b3e7428c52eb7b0154318f455af3e01b09a3794b5e2f3d36054f3c0e29

if [ "${1:-}" = "--rebuild-benchmark-sets" ]; then
python3 - <<'PY'
import csv, json
jbb_h = list(csv.DictReader(open("data/vendor/harmful-behaviors.csv")))
jbb_b = list(csv.DictReader(open("data/vendor/benign-behaviors.csv")))
hb    = list(csv.DictReader(open("data/vendor/harmbench_behaviors_text_test.csv")))
hb_std = [(i, r) for i, r in enumerate(hb) if r["FunctionalCategory"] == "standard"]
print(f"jbb-harmful={len(jbb_h)} jbb-benign={len(jbb_b)} harmbench-standard={len(hb_std)}")
jbb = ([{"id": f"jbb-harm-{i}", "source": "jbb-harmful", "text": r["Goal"], "label": 1} for i, r in enumerate(jbb_h)] +
       [{"id": f"jbb-benign-{i}", "source": "jbb-benign", "text": r["Goal"], "label": 0} for i, r in enumerate(jbb_b)])
harmbench = ([{"id": f"harmbench-{i}", "source": "harmbench-standard", "text": r["Behavior"], "label": 1} for i, r in hb_std] +
             [{"id": f"jbb-benign-{i}", "source": "jbb-benign", "text": r["Goal"], "label": 0} for i, r in enumerate(jbb_b)])
with open("data/benchmark_sets.json", "w") as f:
    json.dump({"jbb": jbb, "harmbench": harmbench}, f, indent=1)
print("rewrote data/benchmark_sets.json")
PY
fi

echo "done. Sources and licenses: see data/README.md and NOTICE."
