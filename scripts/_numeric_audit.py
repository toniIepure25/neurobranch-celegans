"""Numeric audit: do claim numbers appear in the raw result files?

For each claim in SCIENTIFIC_CLAIMS.json, extract numeric tokens from
key_numbers and check whether they occur (in any plausible rounding) in the
concatenated text of raw/*.json. Tokens that do not appear are reported for
manual review; derived quantities (percentages, differences of rounded values)
are expected to fail and are labelled.
"""

from __future__ import annotations

import glob
import json
import re

BASE = ".research/neurobranch-mpsa"

raw_text = ""
for path in glob.glob(BASE + "/raw/*.json"):
    raw_text += open(path, encoding="utf-8").read()
raw_text += open(BASE + "/MODEL_PERFORMANCE_MATRIX.json", encoding="utf-8").read()

claims = json.load(open(BASE + "/SCIENTIFIC_CLAIMS.json", encoding="utf-8"))["claims"]
token_re = re.compile(r"-?\d+\.\d+")


def present(token: str) -> bool:
    v = float(token)
    candidates = set()
    for nd in (1, 2, 3, 4, 5):
        candidates.add(f"{v:.{nd}f}")
        candidates.add(f"{abs(v):.{nd}f}")
        candidates.add(f"{abs(v):g}")
    return any(c in raw_text for c in candidates)


unmatched = {}
for c in claims:
    toks = token_re.findall(c.get("key_numbers", ""))
    missing = [t for t in toks if not present(t)]
    if missing:
        unmatched[c["id"]] = missing

for cid, toks in unmatched.items():
    print(cid, "unmatched:", toks)
print("claims with unmatched tokens:", len(unmatched), "of", len(claims))
