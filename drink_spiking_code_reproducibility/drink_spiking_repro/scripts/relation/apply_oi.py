"""Apply Claude's visual review to the Open Images pairs. python apply_oi.py <data_dir> <review_oi.txt>"""
import csv, sys
d, rev = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(f"{d}/pairs.csv")))
fix = {int(a): b for a, b in (l.split() for l in open(rev) if l.strip())}
sel = lambda r: r["oi_relation"] != "" or r["rule"] != "none" or float(r["geo_gap"]) <= 0.15
n_sel = 0
for i, r in enumerate(rows):
    if sel(r):
        n_sel += 1
        if i in fix:
            r["label"] = "skip" if fix[i] == "-" else fix[i]
            r["reviewed"] = "claude-visual: ambiguous, excluded" if fix[i] == "-" else ("claude-visual: corrected" if fix[i] != r["rule"] else "claude-visual: rule confirmed")
        else:
            r["label"], r["reviewed"] = r["rule"], "claude-visual: rule confirmed"
    else:
        r["label"], r["reviewed"] = "none", "auto: hand not near cup (gap > 0.15 cup heights), not reviewed by eye"
assert all(i < len(rows) and sel(rows[i]) for i in fix), [i for i in fix if not sel(rows[i])][:10]
with open(f"{d}/pairs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
print(n_sel, "reviewed by eye;", Counter(r["label"] for r in rows))
print("changed:", sum(1 for i in fix if fix[i] != "-" and fix[i] != rows[i]["rule"]), "skip:", sum(1 for v in fix.values() if v == "-"))
