"""Spot-check sheet: random reviewed pairs per label. python spotcheck.py <data_dir> <out.jpg> <out.csv>"""
import csv, sys, random, math, cv2, numpy as np
d, out, outcsv = sys.argv[1:4]
rows = list(csv.DictReader(open(f"{d}/pairs.csv")))
random.seed(1)
want = {"holding": 8, "drinking": 8, "over": 6, "touching": 4, "none": 4}
pick = []
for lab, k in want.items():
    c = [(i, r) for i, r in enumerate(rows) if r["label"] == lab and r["reviewed"].startswith("claude-visual")]
    pick += random.sample(c, min(k, len(c)))
T = 300; tiles = []
for n, (i, r) in enumerate(pick):
    im = cv2.imread(f"{d}/images/{r['image']}")[28:]
    k = T / max(im.shape[:2]); im = cv2.resize(im, (int(im.shape[1] * k), int(im.shape[0] * k)))
    t = np.full((T + 22, T, 3), 255, np.uint8); t[22:22 + im.shape[0], :im.shape[1]] = im
    cv2.putText(t, f"{n + 1}. label: {r['label']}", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 1)
    tiles.append(t)
cols = 6; rws = math.ceil(len(tiles) / cols)
S = np.full((rws * (T + 24), cols * (T + 4), 3), 200, np.uint8)
for j, t in enumerate(tiles):
    y, x = (j // cols) * (T + 24), (j % cols) * (T + 4); S[y:y + t.shape[0], x:x + t.shape[1]] = t
cv2.imwrite(out, S, [cv2.IMWRITE_JPEG_QUALITY, 82])
with open(outcsv, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["number", "image", "person", "hand", "cup", "claude_label", "your_label (fill in if wrong)"])
    for n, (i, r) in enumerate(pick):
        w.writerow([n + 1, r["image"], r["person_id"], r["hand"], r["cup_id"], r["label"], ""])
print(len(pick), "pairs")
