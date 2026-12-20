"""Builds train_relation_head.ipynb. Usage: python build_train_relation_notebook.py <relcore.py> <out.ipynb>"""
import json, sys
CORE = open(sys.argv[1]).read()
cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md(r"""
# Drink Guardian: train the hand -> cup relation head

Trains the small **Relate-Anything-style relation head** that `relate_cups_hands.ipynb` uses to decide, for every hand near a cup,
whether it is `none`, `touching`, `holding`, `over` or `drinking` the cup.

- **Input**: the labelled dataset `relation_dataset.zip` (newly labelled `relation_data_*.zip` can be added by name in DATA_ZIPS). Each pair already has its
  SAM features and mask measurements, so **no SAM and no video is needed here**: training takes a few minutes, a GPU is optional.
- **What it does**: (1) loads the pairs, (2) checks the model with **5-fold cross-validation** (pictures / 2-second video chunks
  never appear in both the training and the test part), comparing the **full head**, **geometry only**, **SAM features only**
  and the **hand-written rules**, (3) trains the final head on everything, (4) saves `relation_head.pt` + the scores.

**How to run**: drag `relation_dataset.zip` into the **Files** panel, then Runtime > **Run all**. At the end `relation_head.pt`
and `relation_training_results.zip` download automatically.
""")

md("## 1. Settings")
code(r'''
DATA_ZIPS   = []        # empty = every relation_dataset*.zip in /content. Add newly labelled relation_data_*.zip here by name
EPOCHS      = 80
BATCH       = 32        # frames / pictures per step
LR          = 1e-3
FOLDS       = 5
SEED        = 0
MIN_REVIEWED_ONLY = True    # only pairs whose label was checked (unreviewed rule labels are never used)
''')

md("## 2. Load the dataset")
code(r'''
import os, glob, zipfile, json, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch
''' + "\n" + CORE + r'''

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
zips = DATA_ZIPS or sorted(glob.glob("/content/**/relation_dataset*.zip", recursive=True))
print("using:", zips)
assert zips, "Drag relation_dataset.zip into the Files panel (left), then run this cell again."
ROOT = Path("/content/reldata")
parts = []
for z in zips:
    d = ROOT / Path(z).stem
    zipfile.ZipFile(z).extractall(d)
    parts += sorted({p.parent for p in d.rglob("pairs.csv")})
SAMPLES = []           # one per frame / picture: object features + its labelled pairs
for part in parts:
    df = pd.read_csv(part / "pairs.csv", dtype={"frame": str})
    if MIN_REVIEWED_ONLY:
        df = df[df["reviewed"].astype(str).str.len() > 0]
    df = df[df["label"].isin(REL_CLASSES)]
    z = np.load(part / "features.npz")
    feats, obj_sample, obj_kind = z["feats"].astype(np.float32), z["obj_sample"], z["obj_kind"]
    first = {s: i for i, s in reversed(list(enumerate(obj_sample)))}       # first object index of every sample
    for (src, sid), g in df.groupby(["source", "sample"]):
        m = obj_sample == sid
        t = g["time_s"].iloc[0]
        group = f"{src}|{g['frame'].iloc[0]}" if pd.isna(t) or t == "" else f"{src}|{int(float(t) // 2)}"   # picture, or 2-s chunk of video
        SAMPLES.append({"source": src, "group": group, "feats": feats[m], "kinds": obj_kind[m],
                        "hi": (g["hand_obj"] - first[sid]).to_numpy(), "ci": (g["cup_obj"] - first[sid]).to_numpy(),
                        "geo": g[[f"geo_{n}" for n in GEO_NAMES]].to_numpy(np.float32),
                        "y": g["label"].map(REL_CLASSES.index).to_numpy(), "rule": g["rule"].map(REL_CLASSES.index).to_numpy()})
ALL = pd.concat([pd.read_csv(p / "pairs.csv", dtype={"frame": str}) for p in parts])
ALL = ALL[ALL["label"].isin(REL_CLASSES)]
print(f"{len(SAMPLES)} frames/pictures, {sum(len(s['y']) for s in SAMPLES)} labelled hand-cup pairs from {len(parts)} part(s)")
display(pd.crosstab(ALL["source"], ALL["label"], margins=True))
''')

md("## 3. Training and cross-validation")
code(r'''
from sklearn.metrics import classification_report, confusion_matrix, f1_score

def make_batch(batch):
    N = max(len(s["kinds"]) for s in batch)
    feats = torch.zeros(len(batch), N, 256); kinds = torch.zeros(len(batch), N, dtype=torch.long)
    pad = torch.ones(len(batch), N, dtype=torch.bool)
    pb, pi, pj, geo, y = [], [], [], [], []
    for b, s in enumerate(batch):
        n = len(s["kinds"]); feats[b, :n] = torch.as_tensor(s["feats"]); kinds[b, :n] = torch.as_tensor(s["kinds"]); pad[b, :n] = False
        pb += [b] * len(s["y"]); pi += list(s["hi"]); pj += list(s["ci"]); geo.append(s["geo"]); y += list(s["y"])
    t = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.long, device=DEVICE)
    return (feats.to(DEVICE), kinds.to(DEVICE), pad.to(DEVICE), t(pb), t(pi), t(pj),
            torch.as_tensor(np.concatenate(geo), device=DEVICE), t(y))

def train(samples, use_feats=True, use_geo=True, epochs=EPOCHS, seed=SEED):
    torch.manual_seed(seed); random.seed(seed)
    model = RelationHead(use_feats=use_feats, use_geo=use_geo).to(DEVICE)
    g = np.concatenate([s["geo"] for s in samples])
    model.geo_mean.copy_(torch.as_tensor(g.mean(0))); sd = g.std(0); model.geo_std.copy_(torch.as_tensor(np.where(sd < 1e-6, 1e6, sd + 1e-3), dtype=torch.float32))   # a measurement constant in training (e.g. motion in photos) is switched off
    counts = np.bincount(np.concatenate([s["y"] for s in samples]), minlength=len(REL_CLASSES)) + 1
    weight = torch.as_tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32, device=DEVICE)   # rare relations count more
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        model.train(); order = random.sample(samples, len(samples))
        for i in range(0, len(order), BATCH):
            *x, y = make_batch(order[i:i + BATCH])
            loss = torch.nn.functional.cross_entropy(model(*x), y, weight=weight / weight.mean(), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return model.eval()

@torch.no_grad()
def predict(model, samples):
    out = []
    for i in range(0, len(samples), 64):
        *x, y = make_batch(samples[i:i + 64]); out.append(model(*x).argmax(-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, int)

# grouped K-fold: a picture, or a 2-second piece of video, is never split between training and testing
groups = sorted({s["group"] for s in SAMPLES}); random.Random(SEED).shuffle(groups)
fold_of = {g: i % FOLDS for i, g in enumerate(groups)}
VARIANTS = {"full head (SAM features + geometry)": (True, True), "geometry only": (False, True), "SAM features only": (True, False)}
preds = {k: [] for k in list(VARIANTS) + ["hand-written rules"]}; truth = []
t0 = time.time()
for k in range(FOLDS):
    tr = [s for s in SAMPLES if fold_of[s["group"]] != k]; te = [s for s in SAMPLES if fold_of[s["group"]] == k]
    if not te:
        continue
    truth.append(np.concatenate([s["y"] for s in te])); preds["hand-written rules"].append(np.concatenate([s["rule"] for s in te]))
    for name, (uf, ug) in VARIANTS.items():
        preds[name].append(predict(train(tr, uf, ug), te))
    print(f"fold {k + 1}/{FOLDS} done ({time.time() - t0:.0f} s)")
truth = np.concatenate(truth)
rows = []
for name, p in preds.items():
    p = np.concatenate(p)
    act_t, act_p = truth != 0, p != 0
    rows.append({"model": name, "accuracy": (p == truth).mean(), "macro F1": f1_score(truth, p, average="macro", labels=range(len(REL_CLASSES))),
                 "F1 'over'": f1_score(truth == REL_CLASSES.index("over"), p == REL_CLASSES.index("over"), zero_division=0),
                 "acting vs none F1": f1_score(act_t, act_p)})
RESULTS = pd.DataFrame(rows).round(3)
display(RESULTS)
best = np.concatenate(preds["full head (SAM features + geometry)"])
print(classification_report(truth, best, labels=range(len(REL_CLASSES)), target_names=REL_CLASSES, zero_division=0))
CM = pd.DataFrame(confusion_matrix(truth, best, labels=range(len(REL_CLASSES))), index=[f"true {c}" for c in REL_CLASSES],
                  columns=[f"pred {c}" for c in REL_CLASSES])
display(CM)
''')

md(r"""
## 4. Photos -> video check (optional)
If the dataset has both Open Images photos and video frames: train on the photos only and test on the video frames.
This is the harder, more honest test of whether the head transfers to a fixed bar camera.
""")
code(r'''
photos = [s for s in SAMPLES if s["source"] == "openimages"]; video = [s for s in SAMPLES if s["source"] != "openimages"]
TRANSFER = None
if photos and video:
    yt = np.concatenate([s["y"] for s in video])
    p_full, p_rule = predict(train(photos), video), np.concatenate([s["rule"] for s in video])
    TRANSFER = pd.DataFrame([{"model": n, "accuracy": (p == yt).mean(), "macro F1": f1_score(yt, p, average="macro", labels=range(len(REL_CLASSES)))}
                             for n, p in [("full head trained on photos", p_full), ("hand-written rules", p_rule)]]).round(3)
    display(TRANSFER)
else:
    print("Needs both photos and video frames: skipped.")
''')

md("## 5. Train the final head on everything and save it")
code(r'''
final = train(SAMPLES)
info = {"state_dict": final.state_dict(), "config": {"use_feats": True, "use_geo": True}, "classes": REL_CLASSES,
        "geo_names": GEO_NAMES, "sam_weights": "sam_b.pt", "rules": RULES,
        "trained_on": ALL.groupby("source").size().to_dict(),
        "metrics": RESULTS.set_index("model").loc["full head (SAM features + geometry)"].to_dict(),
        "date": time.strftime("%Y-%m-%d")}
torch.save(info, "/content/relation_head.pt")
OUTD = Path("/content/relation_training"); OUTD.mkdir(exist_ok=True)
RESULTS.to_csv(OUTD / "cross_validation.csv", index=False); CM.to_csv(OUTD / "confusion_matrix.csv")
if TRANSFER is not None:
    TRANSFER.to_csv(OUTD / "photos_to_video.csv", index=False)
import shutil; shutil.copy("/content/relation_head.pt", OUTD)
shutil.make_archive("/content/relation_training_results", "zip", OUTD)
print("saved /content/relation_head.pt and /content/relation_training_results.zip")
try:
    from google.colab import files
    files.download("/content/relation_head.pt"); files.download("/content/relation_training_results.zip")
except Exception:
    print("Download from the Files panel (right-click > Download).")
''')

md(r"""
## What to report
- The **cross-validation table** (section 3): full head vs geometry only vs SAM features only vs hand-written rules. That is the
  ablation for the paper. Quote per-relation numbers from the classification report, especially `over`.
- Say where the labels came from: pre-labelled automatically by the geometry rules, then checked and corrected (see the dataset README).
- Next: put `relation_head.pt` next to `best.pt` in `relate_cups_hands.ipynb` and run your videos.
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(True),
                 **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells]}
json.dump(nb, open(sys.argv[2], "w"), indent=1)
print("wrote", sys.argv[2], len(cells), "cells")
