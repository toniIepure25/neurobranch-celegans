"""Document-level numeric audit.

Extract measured-looking numbers (three or more decimal places) from every
markdown deliverable and check whether each appears in the raw result files,
the performance matrix, or the claims file. Unmatched tokens are grouped by
document for manual review; this is a screening tool, not a verdict.
"""

from __future__ import annotations

import glob
import json
import re
from collections import defaultdict

BASE = ".research/neurobranch-mpsa"

raw_text = ""
for path in glob.glob(BASE + "/raw/*.json"):
    raw_text += open(path, encoding="utf-8").read()
raw_text += open(BASE + "/MODEL_PERFORMANCE_MATRIX.json", encoding="utf-8").read()
claims = json.load(open(BASE + "/SCIENTIFIC_CLAIMS.json", encoding="utf-8"))
raw_text += json.dumps(claims)

token_re = re.compile(r"(?<![\w.])-?\d+\.\d{3,}(?![\w])")


def present(v: float) -> bool:
    for nd in (1, 2, 3, 4, 5):
        if f"{v:.{nd}f}" in raw_text or f"{abs(v):.{nd}f}" in raw_text:
            return True
    return False


report = {}
for path in sorted(glob.glob(BASE + "/*.md")):
    if path.endswith("MANIFEST.md") or path.endswith("HANDOFF_CURRENT.md"):
        continue
    text = open(path, encoding="utf-8").read()
    toks = token_re.findall(text)
    bad = sorted({t for t in toks if not present(float(t))})
    if bad:
        report[path.split("/")[-1]] = bad

for doc, bad in report.items():
    print(f"{doc}: {len(bad)} unmatched -> {bad[:14]}")
print("docs with unmatched tokens:", len(report))
