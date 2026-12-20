"""Builds train_yolo11_cups.ipynb from the cell sources below."""
import json, sys

cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md(r"""
# Train a YOLO11 cup detector (Drink Guardian)

This notebook merges your CVAT exports (format **Ultralytics YOLO Detection 1.0**, with *Save images* on), the Scene 2 zip,
and optionally the Open Images `bar_cups_v1` parts into one dataset, then trains, evaluates and exports YOLO11.
**No Google Drive needed for your data.**

**How to run it**
1. Runtime > Change runtime type > **T4 GPU**.
2. Runtime > **Run all**.
3. Cell 2 collects your zips. If it finds none, it shows a **Choose files** button: pick all your zips at once
   (your CVAT exports, one zip per video, plus `Scene2_Frames_and_Annotations (1).zip`).
   **Faster for big zips:** put the CVAT task numbers in `CVAT_TASK_IDS` (cell 1) and the notebook downloads them from CVAT itself,
   or put the zips in your Drive (top level of My Drive) and they are copied from there, or drag them into the **Files** panel (left).
4. Walk away. Training, evaluation and export run by themselves, and the results are saved automatically (see below).

**Where the results end up (autosave)**
- Every `SAVE_EVERY` epochs and at the end, everything is zipped to `/content/<RUN_NAME>_results.zip`
  (best/last weights, `results.csv`, plots, metrics, ONNX export, split manifest).
- At the end the browser downloads that zip by itself. This only works if the Colab tab is still open and the laptop is awake.
- Safest: set `SAVE_RESULTS_TO_DRIVE = True` in cell 1. This only *writes* the results (~50-150 MB) to
  `MyDrive/drink_guardian_results/`, so your data stays off Drive, and nothing is lost if Colab recycles the runtime while you sleep.

**If Colab disconnects** (see the last section): with Drive saving on, press Run all again with the same zips and
training resumes from the last saved epoch. Without Drive, an idle runtime is usually wiped after about 90 minutes,
so download the zip from the Files panel when you wake up, or re-run.
""")

md("## 1. Settings\nEdit this cell only. Everything else reads from it.")
code(r'''
# ---- where things live --------------------------------------------------
ZIP_DIR      = "/content/uploads"                         # uploaded zips land here (zips dropped in /content are moved here)
SAVE_RESULTS_TO_DRIVE = True                              # True = also write results to Drive (data stays off Drive)
DRIVE_RESULTS = "/content/drive/MyDrive/drink_guardian_results"
RUNS_DIR     = DRIVE_RESULTS if SAVE_RESULTS_TO_DRIVE else "/content/runs"   # training output
SAVE_EVERY   = 5                                          # autosave a results zip every N epochs

# ---- how the zips get here (fastest first; any mix works) ---------------
# 1) Straight from CVAT, server to server (seconds, no browser upload). Task IDs are the numbers in
#    the export names, e.g. task_2723414_dataset_... -> 2723414. You'll be asked for a CVAT access token
#    (CVAT > your avatar > Settings > Personal access tokens) or your CVAT password.
CVAT_HOST     = "https://app.cvat.ai"
CVAT_TASK_IDS = [2695068, 2695116, 2695158, 2723271, 2723303, 2723414]   # your 6 videos
# 2) From Google Drive if it is mounted: zips in DRIVE_ZIP_DIRS are copied to the fast local disk
#    (only names matching DRIVE_ZIP_PATTERNS, so unrelated zips in your Drive are ignored).
DRIVE_ZIP_DIRS = ["/content/drive/MyDrive", "/content/drive/MyDrive/drink_guardian", "/content/drive/MyDrive/Colab Notebooks"]
DRIVE_ZIP_PATTERNS = ["task_*.zip", "bar_cups_*.zip", "Scene2*.zip", "vid*.zip"]
# 3) Direct download links (Dropbox "?dl=1", OneDrive/WeTransfer direct links, etc.)
ZIP_URLS      = []
# 4) Zips dragged into the Files panel (they land in /content). 5) Last resort: the Choose files button (slow for >200 MB).
USE_UPLOAD_BUTTON = True
WORK         = "/content/work"                            # fast local disk for unzipping
DATASET      = "/content/dataset"                         # merged dataset is written here

# ---- classes ------------------------------------------------------------
# Every class name found in any zip must appear here (case-insensitive).
# Map it to the final class, or to None to drop those boxes.
# v1 is a single class "cup" = any drinking vessel; bottles/cans are not labelled.
NAME_MAP = {
    "cup": "cup", "drink": "cup", "glass": "cup", "glasses": "cup", "mug": "cup",
    "wine glass": "cup", "wine_glass": "cup", "beer": "cup", "tumbler": "cup",
    "plastic cup": "cup", "shot glass": "cup",
    "bottle": None, "can": None, "hand": None, "person": None,   # other classes in your CVAT tasks: not trained in v1
}

# ---- splits (by video, never by frame) ---------------------------------
# Source names are the zip names without ".zip" (cell 3 prints them).
# Leave empty for automatic choice. Your own staged recordings make the best TEST set.
VAL_SOURCES   = ["cvat_task_2723303"]   # 268 frames, ~11% of video frames
TEST_SOURCES  = ["cvat_task_2695068"]   # 336 frames, ~13%; the other 4 videos (~76%) train
EXCLUDE       = []          # sources to ignore entirely (e.g. a duplicate export)
VAL_FRACTION  = 0.15        # automatic mode: share of video frames held out for val
TEST_FRACTION = 0.15        # ... and for test
GAP_FRAMES    = 50          # only used if you have a single video: frames dropped between train and val

# ---- frames -------------------------------------------------------------
# CVAT exports every video frame (25 fps = near-identical neighbours). Keeping every Nth frame
# of the TRAIN videos trains faster with almost no loss. Use 1 if you already extracted frames at ~1 fps.
TRAIN_FRAME_STRIDE = 1
EVAL_FRAME_STRIDE  = 1

# ---- Open Images photos (bar_cups_v1_part*.zip) -------------------------
USE_OPEN_IMAGES  = True     # used only if you uploaded the bar_cups_v1_part*.zip files (~1.7 GB, optional)
OPEN_IMAGES_MAX  = None     # e.g. 3000 to cap how many photos are mixed into train

# ---- training -----------------------------------------------------------
MODEL    = "yolo11s.pt"     # "yolo11n.pt" = fastest, "yolo11s.pt" = better on small glasses
IMGSZ    = 960              # glasses are small in a 2160x4096 frame; 960 is faster, 1280 is more accurate
EPOCHS   = 50
TIME_HOURS = 6              # e.g. 5: stop training after this many hours (keeps the best epoch); fits Colab limits
PATIENCE = 25               # stop early if val mAP hasn't improved for this many epochs
BATCH    = -1               # -1 = let Ultralytics pick the largest batch that fits the GPU
RUN_NAME = "cup_yolo11s_v2"
SEED     = 0
''')

md("## 2. Packages, then get your zips\nUses CVAT download, Drive, links and dragged-in files from cell 1. The **Choose files** button only appears if none of those found a zip. For big zips, avoid the button: it is very slow.")
code(r'''
!nvidia-smi -L || echo "No GPU: Runtime > Change runtime type > T4 GPU"
!pip -q install "ultralytics==8.3.203" onnx onnxslim onnxscript

import os, sys, glob, shutil, subprocess, zipfile, time
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
os.makedirs(ZIP_DIR, exist_ok=True)
if SAVE_RESULTS_TO_DRIVE and IN_COLAB and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")
os.makedirs(RUNS_DIR, exist_ok=True)
have = lambda: sorted(glob.glob(f"{ZIP_DIR}/*.zip"))

# 1) CVAT, server to server
if CVAT_TASK_IDS:
    !pip -q install cvat-sdk
    from getpass import getpass
    from cvat_sdk import make_client
    secret = getpass("CVAT access token (or leave empty to use username + password): ").strip()
    kw = {"access_token": secret} if secret else {"credentials": (input("CVAT username: "), getpass("CVAT password: "))}
    with make_client(CVAT_HOST, **kw) as client:
        for tid in CVAT_TASK_IDS:
            out = Path(ZIP_DIR, f"cvat_task_{tid}.zip")
            if out.exists() and zipfile.is_zipfile(out):
                print("already have", out.name); continue
            out.unlink(missing_ok=True)                # an incomplete earlier download
            task = client.tasks.retrieve(tid)
            for attempt in range(20):
                try:
                    print(f"exporting task {tid} ({task.name}) from CVAT ...")
                    task.export_dataset("Ultralytics YOLO Detection 1.0", str(out) + ".part", include_images=True)
                    os.replace(str(out) + ".part", out)
                    break
                except Exception as e:
                    if "409" not in str(e):
                        raise
                    # 409 = CVAT is still preparing this same export from an earlier request: wait and retry
                    print("   CVAT is still preparing this export, retrying in 60 s ...")
                    time.sleep(60)
    del secret, kw

# 2) Drive (only if mounted; never required)
for d in DRIVE_ZIP_DIRS:
    for f in sorted({f for pat in DRIVE_ZIP_PATTERNS for f in glob.glob(f"{glob.escape(d)}/{pat}")}):
        name = os.path.basename(f)
        if name.endswith("_results.zip") or os.path.exists(os.path.join(ZIP_DIR, name)):
            continue
        print("copying from Drive:", f)
        shutil.copy(f, ZIP_DIR)

# 3) direct links
for i, url in enumerate(ZIP_URLS):
    out = Path(ZIP_DIR, f"link_{i}.zip")
    if not out.exists():
        subprocess.run(["wget", "-q", "--show-progress", "-O", str(out), url], check=True)

# 4) dragged into the Files panel (/content): move into ZIP_DIR
for f in glob.glob("/content/*.zip"):
    if not f.endswith("_results.zip"):
        shutil.move(f, os.path.join(ZIP_DIR, os.path.basename(f)))

# 5) last resort: the upload button
if IN_COLAB and USE_UPLOAD_BUTTON and not [f for f in have() if not f.endswith("_results.zip")]:
    from google.colab import files
    print("No zips found. Select ALL zips at once (Ctrl/Cmd+click) and wait for 100%. Slow for big files.")
    for name, data in files.upload().items():
        with open(os.path.join(ZIP_DIR, name), "wb") as f:
            f.write(data)

# A *_results.zip from an earlier session restores that run so cell 8 can resume it
for f in glob.glob(f"{ZIP_DIR}/*_results.zip") + glob.glob("/content/*_results.zip"):
    if not Path(RUNS_DIR, RUN_NAME, "weights", "last.pt").exists():
        print("restoring earlier run from", f)
        zipfile.ZipFile(f).extractall(RUNS_DIR)
    if f.startswith(ZIP_DIR):
        shutil.move(f, "/content/" + os.path.basename(f))

# check every zip opens (a half-finished upload/copy is the usual failure)
for f in have():
    try:
        with zipfile.ZipFile(f) as z:
            bad = z.testzip() if os.path.getsize(f) < 50e6 else None
        assert bad is None, bad
    except Exception as e:
        print(f"BROKEN zip, remove it and get it again: {f} ({e})")

import ultralytics
ultralytics.checks()
print("\nZips in", ZIP_DIR)
for f in have():
    print(f"  {os.path.getsize(f)/1e6:8.1f} MB  {os.path.basename(f)}")
assert have(), "No zips yet: fill CVAT_TASK_IDS, put zips in Drive, or drag them into the Files panel, then re-run this cell."
''')

md("### Autosave helper\nZips everything for this run into `/content/<RUN_NAME>_results.zip` (and copies it to Drive if that's on).")
code(r'''
import zipfile, time
from pathlib import Path
RESULTS_ZIP = f"/content/{RUN_NAME}_results.zip"

def save_results(download=False, note=""):
    """Zip run folders (weights, results.csv, plots, eval, export, manifest) into RESULTS_ZIP."""
    tmp = RESULTS_ZIP + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for d in glob.glob(f"{RUNS_DIR}/{RUN_NAME}*"):
            for p in Path(d).rglob("*"):
                if p.is_file() and not p.name.startswith("epoch"):   # skip periodic epochN.pt copies
                    z.write(p, Path(p).relative_to(RUNS_DIR))
    os.replace(tmp, RESULTS_ZIP)                 # atomic: never leaves a half-written zip
    msg = f"[{time.strftime('%H:%M:%S')}] saved {RESULTS_ZIP} ({os.path.getsize(RESULTS_ZIP)/1e6:.1f} MB) {note}"
    if SAVE_RESULTS_TO_DRIVE:
        shutil.copy(RESULTS_ZIP, DRIVE_RESULTS)
        msg += f" + copied to {DRIVE_RESULTS}"
    print(msg)
    if download and IN_COLAB:
        try:
            from google.colab import files
            files.download(RESULTS_ZIP)
        except Exception as e:
            print("Browser download didn't start (tab closed?). The zip is still at", RESULTS_ZIP, "-", e)
''')

md("## 3. Unzip and find the datasets\nEach zip becomes one *source*. All `bar_cups_v1_part*` zips are unpacked together as one source, `openimages`.")
code(r'''
import re, shutil, zipfile, glob, yaml, subprocess, sys
from pathlib import Path
from collections import Counter, defaultdict

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def clean_name(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")

def is_hidden(p, root):
    rel = p.relative_to(root).parts
    return any(part.startswith(".") or part == "__MACOSX" for part in rel)

shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK)

zips = sorted(p for p in Path(ZIP_DIR).glob("*") if p.suffix.lower() == ".zip")
assert zips, f"No zips in {ZIP_DIR}"
targets = {}                                   # zip -> extract dir
has_v1 = any(z.name.startswith("bar_cups_v1_part") for z in zips)
for z in zips:
    if z.name.startswith(("bar_cups_v1_part", "bar_cups_v0", "bar_cups_v1_labels")) and not z.name.startswith("bar_cups_v1_changes"):
        if not USE_OPEN_IMAGES or (has_v1 and z.name.startswith("bar_cups_v0")):
            print("skipping", z.name, "(v1 parts present)" if has_v1 else "(USE_OPEN_IMAGES=False)")
            continue
        targets[z] = Path(WORK) / "openimages"   # v1 (cleaned) preferred; v0 used if that's all you have
    elif z.name.startswith("bar_cups_v1_changes"):
        print("skipping", z.name, "(preview only)")
        continue
    else:
        targets[z] = Path(WORK) / clean_name(z.stem)

broken = []
for z, out in targets.items():
    print("unzipping", z.name, "->", out)
    try:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
    except zipfile.BadZipFile:
        broken.append(z.name)
        print(f"   SKIPPED: {z.name} is incomplete or not a zip ({z.stat().st_size/1e6:.0f} MB). Copy/upload it again.")
if broken:
    print("\nWARNING: continuing without", broken)

# bar_cups_v1_labels.zip (2 MB) holds only labels: fetch its photos from the public Open Images bucket (~2 min)
for g in Path(WORK, "openimages").rglob("get_images.py"):
    print("downloading Open Images photos for", g.parent.name, "...")
    subprocess.run([sys.executable, str(g)], check=False)

def read_names(yaml_path):
    """Class names from a data.yaml (dict or list) or a CVAT obj.names file."""
    if yaml_path.name == "obj.names":
        return {i: n.strip() for i, n in enumerate(yaml_path.read_text().splitlines()) if n.strip()}
    names = yaml.safe_load(yaml_path.read_text()).get("names", {})
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {int(k): str(v) for k, v in names.items()}

# A source = a folder holding data.yaml (or obj.names). A zip can hold several.
SOURCES = {}
for out in sorted(set(targets.values())):
    roots = [p for p in out.rglob("data.yaml") if not is_hidden(p, out)]
    roots += [p for p in out.rglob("obj.names") if not is_hidden(p, out)]
    seen = set()
    for meta in sorted(roots, key=lambda p: len(p.parts)):
        root = meta.parent
        if any(root == s or s in root.parents for s in seen):
            continue
        seen.add(root)
        name = out.name if len(roots) == 1 or root == out else f"{out.name}__{clean_name(root.name)}"
        if name in EXCLUDE or out.name in EXCLUDE:
            print("excluded:", name); continue
        SOURCES[name] = {"root": root, "names": read_names(meta),
                         "kind": "photos" if out.name == "openimages" else "video"}
    if not seen and out.name == "openimages":       # data.yaml lives in part1; the photos are cup-only anyway
        for root in {p.parent.parent.parent for p in out.rglob("labels/*/*.txt")}:
            SOURCES[f"openimages__{clean_name(root.name)}"] = {"root": root, "names": {0: "cup"}, "kind": "photos"}
            seen.add(root)
    if not seen:
        print(f"WARNING: no data.yaml / obj.names inside {out.name}; was it exported as Ultralytics YOLO Detection?")

for n, s in SOURCES.items():
    print(f"{n:45s} {s['kind']:6s} classes={s['names']}")
''')

md("## 4. Unify class names and IDs\nCounts the boxes per class in every source, then builds the ID mapping from `NAME_MAP`. Stops if a name is not in `NAME_MAP`.")
code(r'''
FINAL_NAMES = []
for v in NAME_MAP.values():
    if v is not None and v not in FINAL_NAMES:
        FINAL_NAMES.append(v)
FINAL_ID = {n: i for i, n in enumerate(FINAL_NAMES)}

def label_for(img, root):
    """images/<split>/x.jpg -> labels/<split>/x.txt (Ultralytics rule), else a .txt next to the image."""
    rel = img.relative_to(root).parts
    if "images" in rel:
        i = len(rel) - 1 - rel[::-1].index("images")
        cand = root.joinpath(*rel[:i], "labels", *rel[i+1:]).with_suffix(".txt")
        if cand.exists():
            return cand
    cand = img.with_suffix(".txt")
    return cand if cand.exists() else None

unknown = defaultdict(set)
for n, s in SOURCES.items():
    # only frames under images/ (skips previews such as Scene2/audit/*.jpg); CVAT layout is images/<split>/
    base = s["root"] / "images" if (s["root"] / "images").is_dir() else s["root"]
    s["images"] = sorted(p for p in base.rglob("*")
                         if p.suffix.lower() in IMG_EXT and not is_hidden(p, s["root"]))
    counts, missing = Counter(), 0
    for img in s["images"]:
        lab = label_for(img, s["root"])
        if lab is None:
            missing += 1; continue
        for line in lab.read_text().split("\n"):
            if line.strip():
                counts[int(float(line.split()[0]))] += 1
    s["remap"] = {}
    for cid, cname in s["names"].items():
        key = cname.strip().lower()
        if key not in {k.lower() for k in NAME_MAP}:
            unknown[cname].add(n); continue
        target = {k.lower(): v for k, v in NAME_MAP.items()}[key]
        s["remap"][cid] = None if target is None else FINAL_ID[target]
    for cid in counts:
        if cid not in s["names"]:
            unknown[f"<id {cid} not in data.yaml>"].add(n)
    print(f"{n:45s} images={len(s['images']):6d} no_label_file={missing:5d} (kept as empty frames) boxes per class: "
          + ", ".join(f"{s['names'].get(c, c)}={k}" for c, k in sorted(counts.items())))
    if len(s["images"]) == 0:
        print("   WARNING: no images. Re-export from CVAT with 'Save images' switched on.")

if unknown:
    raise SystemExit("Add these class names to NAME_MAP in cell 1 (map to 'cup' or None), then re-run cells 3-4:\n"
                     + "\n".join(f"  {k!r} in {sorted(v)}" for k, v in unknown.items()))
print("\nFinal classes:", dict(enumerate(FINAL_NAMES)))
''')

md("## 5. Split by video\nWhole videos go to train, val or test, so near-identical neighbouring frames never sit on both sides. Open Images photos always go to train.\n\nIt also checks for the same frames exported twice (for example Scene 2 in two zips).")
code(r'''
import hashlib, random
random.seed(SEED)

# --- duplicate check: hash a sample of frames from each video source ---
def h(p):
    return hashlib.md5(p.read_bytes()).hexdigest()
fingerprints = {}
for n, s in SOURCES.items():
    if s["kind"] != "video" or not s["images"]:
        continue
    sample = s["images"][:: max(1, len(s["images"]) // 10)][:10]
    fingerprints[n] = {h(p) for p in sample}
names = list(fingerprints)
for i, a in enumerate(names):
    for b in names[i+1:]:
        if a in SOURCES and b in SOURCES and fingerprints[a] & fingerprints[b]:
            print(f"WARNING: {a} and {b} contain identical frames (same video exported twice?). "
                  f"Using {a} and skipping {b}; put the one you don't want in EXCLUDE to choose.")
            del SOURCES[b]

videos = {n: s for n, s in SOURCES.items() if s["kind"] == "video" and s["images"]}
for n in VAL_SOURCES + TEST_SOURCES:
    assert n in videos, f"{n!r} is not a video source. Choose from {sorted(videos)}"

split_of = {}                       # source -> split
for n in VAL_SOURCES:  split_of[n] = "val"
for n in TEST_SOURCES: split_of[n] = "test"
free = [n for n in videos if n not in split_of]
random.shuffle(free)
total = sum(len(v["images"]) for v in videos.values())

def pick(split, frac):
    """Move whole videos from `free` to `split` until about frac of all video frames; keep >=1 for train."""
    target, got = frac * total, 0
    while len(free) > 1:
        n = min(free, key=lambda k: abs(len(videos[k]["images"]) - (target - got)))
        size = len(videos[n]["images"])
        if got and got + size > 1.3 * target:
            break
        free.remove(n); split_of[n] = split; got += size
        if got >= 0.7 * target:
            break

if not TEST_SOURCES and not VAL_SOURCES and len(free) >= 3:
    pick("test", TEST_FRACTION)
if not VAL_SOURCES and len(free) >= 2:
    pick("val", VAL_FRACTION)
for n in free:
    split_of[n] = "train"
if "test" not in split_of.values():
    print("No test video: add a 3rd video (or set TEST_SOURCES) for an honest test score.")

# --- build the item list: (source, image, split) ---
items = []
SINGLE_VIDEO = "val" not in split_of.values()
for n, s in SOURCES.items():
    imgs = s["images"]
    if s["kind"] == "photos":
        if OPEN_IMAGES_MAX:
            imgs = random.sample(imgs, min(OPEN_IMAGES_MAX, len(imgs)))
        items += [(n, p, "train") for p in imgs]
    elif SINGLE_VIDEO:
        # one continuous clip: first 80% train, a gap, then the rest val. Not a real generalisation test.
        cut = int(len(imgs) * 0.8)
        items += [(n, p, "train") for p in imgs[:cut:TRAIN_FRAME_STRIDE]]
        items += [(n, p, "val") for p in imgs[cut + GAP_FRAMES::EVAL_FRAME_STRIDE]]
        print(f"Only one video ({n}): time-based split with a {GAP_FRAMES}-frame gap. "
              "Val scores will be optimistic; add more videos.")
    else:
        sp = split_of[n]
        stride = TRAIN_FRAME_STRIDE if sp == "train" else EVAL_FRAME_STRIDE
        items += [(n, p, sp) for p in imgs[::stride]]

assert any(sp == "val" for _, _, sp in items), "No validation images. Add a video or set VAL_SOURCES."
print("\nsource -> split")
for n in SOURCES:
    c = Counter(sp for src, _, sp in items if src == n)
    print(f"  {n:45s} {dict(c)}")
print("\ntotal:", dict(Counter(sp for _, _, sp in items)))
''')

md("## 6. Write the merged dataset and `data.yaml`\nFiles are renamed `<source>__<frame>` so frame names from different videos never collide. Boxes are re-numbered to the final class IDs and clipped to the image.")
code(r'''
import csv
shutil.rmtree(DATASET, ignore_errors=True)
stats = Counter()
rows = []
for n, img, sp in items:
    s = SOURCES[n]
    stem = f"{n}__{clean_name(img.relative_to(s['root']).with_suffix('').as_posix())}"
    dst_img = Path(DATASET, "images", sp, stem + img.suffix.lower())
    dst_lab = Path(DATASET, "labels", sp, stem + ".txt")
    dst_img.parent.mkdir(parents=True, exist_ok=True); dst_lab.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(img, dst_img)          # same disk: hard link, no copy
    except OSError:
        shutil.copy2(img, dst_img)
    out = []
    lab = label_for(img, s["root"])
    for line in (lab.read_text().split("\n") if lab else []):
        f = line.split()
        if len(f) < 5:
            continue
        new = s["remap"].get(int(float(f[0])))
        if new is None:
            stats["dropped (mapped to None)"] += 1; continue
        if len(f) > 5:                         # polygon -> its bounding box
            xs, ys = list(map(float, f[1::2])), list(map(float, f[2::2]))
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        else:
            cx, cy, w, hh = map(float, f[1:5])
            x0, x1, y0, y1 = cx - w/2, cx + w/2, cy - hh/2, cy + hh/2
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(1, x1), min(1, y1)
        if x1 - x0 < 1e-4 or y1 - y0 < 1e-4:
            stats["dropped (degenerate box)"] += 1; continue
        out.append(f"{new} {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}")
        stats[f"boxes {sp}"] += 1
    dst_lab.write_text("\n".join(out) + ("\n" if out else ""))
    stats[f"images {sp}"] += 1
    stats[f"empty images {sp}"] += not out
    rows.append({"file": dst_img.name, "split": sp, "source": n, "original": str(img.relative_to(s["root"])), "boxes": len(out)})

splits = {sp: f"images/{sp}" for sp in ("train", "val", "test") if Path(DATASET, "images", sp).exists()}
DATA_YAML = f"{DATASET}/data.yaml"
with open(DATA_YAML, "w") as f:
    yaml.safe_dump({"path": DATASET, **splits, "names": dict(enumerate(FINAL_NAMES))}, f, sort_keys=False)

# keep a record on Drive of exactly which frames went where
os.makedirs(f"{RUNS_DIR}/{RUN_NAME}_dataset", exist_ok=True)
with open(f"{RUNS_DIR}/{RUN_NAME}_dataset/split_manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
shutil.copy(DATA_YAML, f"{RUNS_DIR}/{RUN_NAME}_dataset/data.yaml")

for k in sorted(stats):
    print(f"  {k:28s} {stats[k]}")
print(open(DATA_YAML).read())
''')

md("## 7. Look at a few labelled frames\nIf boxes are shifted or on the wrong objects here, fix the export before training.")
code(r'''
import cv2, matplotlib.pyplot as plt
fig, axes = plt.subplots(len(splits), 4, figsize=(16, 4.5 * len(splits)), squeeze=False)
for r, sp in enumerate(splits):
    files = sorted(Path(DATASET, "images", sp).iterdir())
    for c, p in enumerate(random.sample(files, min(4, len(files)))):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB); H, W = im.shape[:2]
        for line in Path(DATASET, "labels", sp, p.stem + ".txt").read_text().split("\n"):
            if line.strip():
                k, cx, cy, w, hh = map(float, line.split())
                cv2.rectangle(im, (int((cx-w/2)*W), int((cy-hh/2)*H)), (int((cx+w/2)*W), int((cy+hh/2)*H)),
                              (0, 255, 0), max(2, W // 400))
        axes[r][c].imshow(im); axes[r][c].set_title(f"{sp}: {p.name[:40]}", fontsize=8)
    for ax in axes[r]: ax.axis("off")
plt.tight_layout(); plt.show()
''')

md("## 8. Train\nAutosaves every `SAVE_EVERY` epochs. If `last.pt` from an earlier run is found (Drive saving on, or same runtime), it resumes instead of starting over.")
code(r'''
from ultralytics import YOLO

def autosave_cb(trainer):
    if (trainer.epoch + 1) % SAVE_EVERY == 0:
        save_results(note=f"(epoch {trainer.epoch + 1})")

last = Path(RUNS_DIR, RUN_NAME, "weights", "last.pt")
try:
    if last.exists():
        print("Resuming", last)
        model = YOLO(str(last))
        model.add_callback("on_fit_epoch_end", autosave_cb)
        try:
            model.train(resume=True)
        except Exception as e:                # e.g. that run had already finished
            print("Not resumed:", e)
    else:
        model = YOLO(MODEL)                   # COCO-pretrained YOLO11
        model.add_callback("on_fit_epoch_end", autosave_cb)
        model.train(
            data=DATA_YAML, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, patience=PATIENCE,
            project=RUNS_DIR, name=RUN_NAME, exist_ok=True, seed=SEED,
            save_period=SAVE_EVERY, time=TIME_HOURS,           # also keeps weights/epochN.pt on disk
            cos_lr=True, close_mosaic=10,
            fliplr=0.5, degrees=5, scale=0.5, # fixed camera: mild geometry, no vertical flips
            workers=2, plots=True,
        )
finally:
    save_results(note="(training ended)")     # runs even if training crashed or was stopped
BEST = str(Path(RUNS_DIR, RUN_NAME, "weights", "best.pt"))
print("best weights:", BEST)
''')

md("## 9. Evaluate\nval = the held-out videos used to pick the best epoch. test = videos the model never influenced; report this number.")
code(r'''
from IPython.display import Image, display
best = YOLO(BEST)
results = {}
for sp in [s for s in ("val", "test") if s in splits]:
    m = best.val(data=DATA_YAML, split=sp, imgsz=IMGSZ, batch=8, project=RUNS_DIR, name=f"{RUN_NAME}_eval_{sp}", exist_ok=True)
    line = f"{sp:5s} mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}  precision={m.box.mp:.3f}  recall={m.box.mr:.3f}"
    results[sp] = line; print("\n" + line)

# per-video breakdown of the test (or val) split
sp = "test" if "test" in splits else "val"
for src in sorted({r["source"] for r in rows if r["split"] == sp}):
    sub = Path(WORK, "per_source", src)
    shutil.rmtree(sub, ignore_errors=True)
    (sub / "images").mkdir(parents=True); (sub / "labels").mkdir()
    for r in rows:
        if r["split"] == sp and r["source"] == src:
            os.link(Path(DATASET, "images", sp, r["file"]), sub / "images" / r["file"])
            os.link(Path(DATASET, "labels", sp, Path(r["file"]).stem + ".txt"), sub / "labels" / (Path(r["file"]).stem + ".txt"))
    y = sub / "data.yaml"
    y.write_text(yaml.safe_dump({"path": str(sub), "train": "images", "val": "images", "names": dict(enumerate(FINAL_NAMES))}))
    m = best.val(data=str(y), imgsz=IMGSZ, batch=8, plots=False, verbose=False, project=str(WORK), name="pv", exist_ok=True)
    line = f"  {sp} video {src:40s} mAP50={m.box.map50:.3f} recall={m.box.mr:.3f}"
    results[f"{sp}:{src}"] = line; print(line)
Path(RUNS_DIR, RUN_NAME, "metrics_summary.txt").write_text("\n".join(results.values()) + "\n")
save_results(note="(after evaluation)")

ev = Path(RUNS_DIR, f"{RUN_NAME}_eval_{sp}")
for f in ("BoxPR_curve.png", "confusion_matrix.png", "val_batch0_pred.jpg"):
    if (ev / f).exists():
        print(f); display(Image(filename=str(ev / f), width=800))
''')

md("## 10. Try it on frames or a video")
code(r'''
# Predictions on a few held-out frames
sp = "test" if "test" in splits else "val"
sample = random.sample(sorted(Path(DATASET, "images", sp).iterdir()), min(4, len(list(Path(DATASET, "images", sp).iterdir()))))
for r in best.predict([str(p) for p in sample], imgsz=IMGSZ, conf=0.25, verbose=False):
    plt.figure(figsize=(6, 10)); plt.imshow(r.plot()[:, :, ::-1]); plt.axis("off"); plt.show()

# Optional: run on a whole video from Drive and save the annotated video next to the runs
VIDEO = ""   # e.g. "/content/my_staged_table_01.mp4" (drag it into the Files panel)
if VIDEO:
    best.predict(VIDEO, imgsz=IMGSZ, conf=0.25, save=True, project=RUNS_DIR, name=f"{RUN_NAME}_video", exist_ok=True, stream=False)
    print("saved to", Path(RUNS_DIR, f"{RUN_NAME}_video"))
''')

md("## 11. Export\n`best.pt` works in Python with Ultralytics. ONNX runs almost anywhere (OpenCV, ONNX Runtime). TensorRT is fastest on an NVIDIA box but must be built on the target GPU, so it's left commented out.")
code(r'''
export_dir = Path(RUNS_DIR, RUN_NAME, "export"); export_dir.mkdir(exist_ok=True)
shutil.copy(BEST, export_dir / f"{RUN_NAME}.pt")
try:
    onnx_path = best.export(format="onnx", imgsz=IMGSZ, simplify=True, dynamic=False)
    shutil.copy(onnx_path, export_dir / f"{RUN_NAME}.onnx")
except Exception as e:                        # the .pt is enough to keep going; don't lose the final save
    print("ONNX export failed:", e)
# best.export(format="engine", imgsz=IMGSZ, half=True)     # TensorRT, run on the deployment GPU
# best.export(format="tflite", imgsz=640)                   # phones / edge
print("exported to", export_dir)
for f in sorted(export_dir.iterdir()):
    print(f"  {f.stat().st_size/1e6:6.1f} MB  {f.name}")
save_results(download=True, note="(final)")
''')

md(r"""
## Notes
- **Honest numbers come from the test videos.** Ideally they are your own staged recordings from the real camera angle. The movie/TV clips are fine for internal research training but not for a published benchmark.
- **More videos beat more epochs.** If test recall is low, add another CVAT-labelled video rather than training longer.
- **Recovering after a disconnect or a night's sleep.**
  - Tab still open: everything is in `/content/<RUN_NAME>_results.zip`. Right-click it in the Files panel > Download.
  - `SAVE_RESULTS_TO_DRIVE = True`: the zip is in `MyDrive/drink_guardian_results/`. To *continue* an unfinished training,
    press Run all again (upload the same zips); cell 8 finds `last.pt` there and resumes from that epoch.
  - Runtime wiped and no Drive: use the last results zip you downloaded. Press Run all and upload it together with
    the data zips (keep its name, `<RUN_NAME>_results.zip`). Cell 2 restores it and cell 8 resumes from its last epoch.
    If you never got a zip, re-run from scratch.
  - In the results zip: `<RUN_NAME>/weights/best.pt` (use this), `results.csv` (per-epoch metrics), `metrics_summary.txt`
    (val/test scores), `export/` (ONNX), `<RUN_NAME>_dataset/split_manifest.csv` (which frame was in which split).
- **Next round:** use `best.pt` to pre-label new videos (`cup_dataset/scripts/02_prefilter_and_prelabel.py --detector custom:best.pt`), correct them in CVAT, upload the new export with the others and re-run.
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}},
      "cells": []}
for i, (t, s) in enumerate(cells):
    c = {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True), "id": f"c{i:02d}"}
    if t == "code":
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1], len(cells), "cells")
