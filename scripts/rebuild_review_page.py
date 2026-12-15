#!/usr/bin/env python3
"""Rebuild disagreement_review_v2.html after regenerating reports/review_cases_v4.json.

The embedded case JSON must never contain HTML-significant sequences: the HTML5
raw-text double-escape rule (a <!-- inside <script>, later flipped by a <script
payload, or a </script> literally present) silently swallows the rest of the
document and no JS runs. Escaping every '<' as < is JSON-valid and decodes
back identically.

Usage:
  python scripts/rebuild_review_page.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "reports" / "disagreement_review_v2.html"
CASES = ROOT / "reports" / "review_cases_v4.json"
START = '<script id="caseData" type="application/json">'

def main() -> int:
    src = PAGE.read_text(encoding="utf-8")
    i = src.index(START) + len(START)
    j = src.index("</script>", i)
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    safe = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    for pat in ("<!--", "<script", "</script", "<!", "</"):
        if pat.lower() in safe.lower():
            print(f"refusing: embedded JSON still contains {pat!r}", file=sys.stderr)
            return 1
    PAGE.write_text(src[:i] + safe + src[j:], encoding="utf-8")
    print(f"embedded {len(cases)} cases into {PAGE}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
