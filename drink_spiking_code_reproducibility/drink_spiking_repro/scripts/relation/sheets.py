"""Contact sheets for reviewing pairs: python sheets.py <data_dir> <out_prefix> <filter_expr> [per_sheet]"""
import csv, sys, cv2, numpy as np, math
d, pre, expr = sys.argv[1], sys.argv[2], sys.argv[3]
per = int(sys.argv[4]) if len(sys.argv) > 4 else 24
rows = list(csv.DictReader(open(f"{d}/pairs.csv")))
sel = [(i, r) for i, r in enumerate(rows) if eval(expr, {"r": r, "float": float})]
print(len(sel), "pairs")
T = 300
for s in range(0, len(sel), per):
    tiles = []
    for i, r in sel[s:s + per]:
        im = cv2.imread(f"{d}/images/{r['image']}")
        im = im[28:]                                  # drop the title bar
        k = T / max(im.shape[:2]); im = cv2.resize(im, (int(im.shape[1] * k), int(im.shape[0] * k)))
        tile = np.full((T + 22, T, 3), 255, np.uint8); tile[22:22 + im.shape[0], :im.shape[1]] = im
        cv2.putText(tile, f"#{i} P{r['person_id']}{r['hand']} c{r['cup_id']} {r['rule'][:5]} OI:{r.get('oi_relation','')}", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
        tiles.append(tile)
    cols = 5; rws = math.ceil(len(tiles) / cols)
    sheet = np.full((rws * (T + 24), cols * (T + 4), 3), 200, np.uint8)
    for j, t in enumerate(tiles):
        y, x = (j // cols) * (T + 24), (j % cols) * (T + 4); sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
    cv2.imwrite(f"{pre}_{s // per:02d}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
