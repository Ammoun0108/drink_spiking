# Ownership-aware drink-spiking detection: code and reproducibility package

Companion material for the paper *"Ownership-Aware Video Surveillance for Potential Drink-Spiking Detection"*
(A. Ben Abdelkader and V. Pentsos, University of Detroit Mercy).

This package contains every script and notebook used to build the datasets, train the two learned components
(cup detector and relation head), run the full pipeline on video, and compute every number and figure in the paper.
The dataset sources, preprocessing, splits and what is not redistributed are described in [`DATASET.md`](DATASET.md).

---

## 0. What is where

```
README.md                      this file
DATASET.md                     dataset access, preprocessing, custom splits, privacy notes
requirements.txt               Python packages (the notebooks install these themselves)
notebooks/
  train_yolo11_cups.ipynb      STAGE 1  train + evaluate the YOLO11s cup detector   (paper: cup_yolo11s_v1)
  train_relation_head.ipynb    STAGE 2  train + cross-validate the relation head      (paper: relation_head.pt)
  relate_cups_hands_v2.ipynb   STAGE 3  full pipeline on video + evaluation + runtime + paper figures/tables  (ALL paper results)
  relate_cups_hands.ipynb      v1 of stage 3 (distance / rules / learned alerts only; v2 re-runs these as baselines)
  track_cups_hands.ipynb       earlier tracking-only notebook (detector + pose + ownership, distance alert)
  train_yolo11_cups_v2.ipynb   later detector variant (different split, not used for the paper numbers)
scripts/
  dataset/                     cup-dataset construction (frames, pre-labels, batches, Open Images fetch + cleaning, training)
  relation/                    relation-dataset construction (relcore.py = shared relation code, pair building, review application)
weights/
  cup_yolo11s_v1_best.pt       trained cup detector used in the paper (18.3 MB)
  relation_head.pt             trained relation head used in the paper (1.4 MB)
data/
  bar_cups_v1_labels.zip       Open Images part of the cup dataset: YOLO labels + image URL list + get_images.py (2.3 MB)
  relation_dataset.zip         relation dataset: per-pair SAM features, geometry and labels (2.6 MB)
  cup_annotation_guide.md      labelling rules for the "cup" class
configs/
  pipeline_settings_v2.py      every pipeline threshold used in the paper (copy of the notebook's settings cell)
  ground_truth_staged.json     ground-truth spiking / harmless / ambiguous intervals of the three staged clips
  detector_data.yaml           YOLO data file of the detector run
  split_manifest.csv           every training / val / test image of the detector run, with its source video and box count
expected_outputs/
  detector/                    args.yaml, results.csv (per-epoch), metrics_summary.txt of the paper's detector run
  pipeline/                    tables.md, sam_score_comparison.csv, sam_runtime_comparison.csv, *_incidents.txt (paper run)
```

SHA-256 of the weights (to check you are using the paper's models):

```
1697f2fb9c3a19a45e334d33a50b35cbe7388c9257c42c57d39afa597fcc0414  weights/cup_yolo11s_v1_best.pt
96ae0e7d30cb47ca0f220ca2dc1396f514ec193908082860e5ba91cfa77a4715  weights/relation_head.pt
```

You can skip stages 1 and 2 and go straight to stage 3 with the provided weights.

---

## 1. Installation

### Recommended: Google Colab (what the paper used)
1. Open a notebook from `notebooks/` in Colab (File > Upload notebook).
2. Runtime > Change runtime type > **T4 GPU**.
3. Runtime > **Run all**. The first code cell of each notebook installs its packages
   (`pip install "ultralytics==8.3.203" lap` plus what that notebook needs). Nothing else has to be installed.

All paper numbers were produced on a Colab **NVIDIA T4** (16 GB), PyTorch FP32, `ultralytics==8.3.203`.
Google Drive is never required (`SAVE_TO_DRIVE = False` / `SAVE_RESULTS_TO_DRIVE = False` by default).

### Local (Linux / macOS / Windows, Python 3.10-3.13)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # install a CUDA build of torch first if you have an NVIDIA GPU
pip install jupyter
jupyter notebook notebooks/relate_cups_hands_v2.ipynb
```
The notebooks use Colab paths (`/content/...`). Locally, either create a `/content` folder you can write to, or change the
paths in the first cells (`OUT`, `/content/...`). The `!pip` and `files.download` lines are skipped harmlessly outside Colab
(downloads fall back to "use the Files panel").

Model weights that are not in this package are downloaded automatically by Ultralytics on first use:
`yolo11s.pt` (COCO start point for the detector), `yolo11s-pose.pt` (pose), `mobile_sam.pt` (MobileSAM) and `sam_b.pt` (SAM ViT-B).

---

## 2. Stage 1: cup detector (`notebooks/train_yolo11_cups.ipynb`)

**Purpose**: single-class YOLO11s detector, `cup` = any drinking vessel.

**Inputs** (drag into the Colab Files panel, or set the options in cell 1):
- `data/bar_cups_v1_labels.zip`: the notebook finds `get_images.py` inside and downloads the 6,728 Open Images photos
  (about 1.7 GB, about 2 minutes on Colab) from the public Open Images bucket.
- The six annotated bar-video tasks (CVAT, `cvat_task_<id>.zip`). These are not redistributable (see `DATASET.md`);
  with project access, put the IDs in `CVAT_TASK_IDS` and the notebook downloads them from CVAT.
  Without them you can still train on Open Images alone, or on your own CVAT exports (format *Ultralytics YOLO Detection 1.0*).

**Settings used in the paper** (already set in cell 1 of the provided notebook):

| setting | value |
|---|---|
| `MODEL` | `yolo11s.pt` (COCO-pretrained) |
| `IMGSZ` | 960 |
| `EPOCHS` / `TIME_HOURS` / `PATIENCE` | 50 / 6 h / 25 (the run stopped at 48 epochs, best val mAP50 around epoch 29) |
| `BATCH` | -1 (auto; Ultralytics chose 13 on a T4) |
| `VAL_SOURCES` | `cvat_task_2723414` (bar video, 6 drinks per frame) |
| `TEST_SOURCES` | `cvat_task_2695068` (bar video, 1 drink per frame) |
| `TRAIN_FRAME_STRIDE` | 3 (every 3rd frame of the training videos) |
| `SEED` | 0, `deterministic=True`, `cos_lr=True`, `close_mosaic=10` |

The full Ultralytics argument list is in `expected_outputs/detector/args.yaml`.

**Run**: Runtime > Run all. Sections: 1 settings, 2 install + collect zips, 3 unzip sources, 4 unify class names,
5 split by video, 6 write the merged dataset and `data.yaml`, 7 look at labelled frames, 8 train, 9 evaluate on val and test,
10 try on frames or a video, 11 export (ONNX). Results are autosaved every 5 epochs.

**Expected outputs**: `/content/cup_yolo11s_v1_results.zip` with `weights/best.pt`, `results.csv`, PR/F1 curves,
confusion matrices, `metrics_summary.txt`, `split_manifest.csv`, ONNX export. Expected numbers (paper):

```
val   mAP50=0.688  mAP50-95=0.355  precision=0.744  recall=0.581
test  mAP50=0.994  mAP50-95=0.705  precision=0.980  recall=0.973
```
The test video is easy (one drink per frame); the paper reports the val video as the held-out result.
Small differences (about +/-0.02 mAP) are normal between GPU runs.

**Optional, building the cup dataset from raw video yourself** (`scripts/dataset/`, how `bar_cups_v1` was made):
```bash
S=scripts/dataset
python $S/01_extract_frames.py --videos raw_videos --out work/frames --fps 1                      # sharp, de-duplicated frames
python $S/02_prefilter_and_prelabel.py --images work/frames --out work/prelabel \
       --detector coco:yolo11x.pt --device 0                                                       # drop cup-free frames, pre-label
python $S/03_select_batch.py --images work/frames --prelabel work/prelabel --out work/batches/batch_01 --n 300
#   correct the batch in CVAT (label "cup"), export YOLO 1.1, copy the .txt files into work/batches/batch_01/verified/
python $S/04_build_dataset.py --batches work/batches --out dataset --test-videos <video_name>     # split by video
python $S/05_train.py --data dataset/data.yaml --model yolo11s.pt --imgsz 960
# Open Images part (to get the paper's exact photos, use data/bar_cups_v1_labels.zip + get_images.py instead):
python $S/fetch_openimages.py --out work/openimages --splits validation test train --max-images <N>
python $S/clean_openimages.py --dataset <bar_cups_v0> --out <bar_cups_v1> --boxes-csv <Open Images box CSVs cached by fetch_openimages.py>
python $S/preview_labels.py --help                                                                 # draw boxes for checking
```
Each script prints its options with `--help`. `build_train_notebook.py` / `build_track_notebook.py` generated the notebooks;
the notebooks in `notebooks/` are the authoritative versions.

---

## 3. Stage 2: relation head (`notebooks/train_relation_head.ipynb`)

**Purpose**: small Relate-Anything-style classifier that labels each hand-cup pair as
`none / touching / holding / over / drinking` from SAM ViT-B mask features (256-d) plus 13 geometric measurements.
In the paper it is the *learned* baseline; the final system (v2) uses the hand-written relations and cue scoring instead.

**Input**: `data/relation_dataset.zip` (drag into the Files panel). No video or SAM run is needed: features are precomputed.

**Settings**: `EPOCHS=80, BATCH=32, LR=1e-3, FOLDS=5, SEED=0, MIN_REVIEWED_ONLY=True` (cell 1).

**Run**: Runtime > Run all (a few minutes; GPU optional). Steps: load pairs, 5-fold grouped cross-validation (a photo or a
2-second video chunk never appears in both train and test) comparing *full head*, *geometry only*, *SAM features only* and
*hand-written rules*; then train the final head on all reviewed pairs.

**Expected outputs**: `/content/relation_head.pt` and `/content/relation_training_results.zip`
(`cross_validation.csv`, `confusion_matrix.csv`, `photos_to_video.csv`). The paper's head (stored metrics inside `relation_head.pt`):
trained on 1,333 Open Images + 497 Scene2 pairs; accuracy 0.866, macro-F1 0.457, acting-vs-none F1 0.788, F1 for `over` 0.045
(only 22 `over` examples exist; this is why the learned baseline misses spiking acts in the paper).

**Optional, rebuilding the relation dataset** (`scripts/relation/`): `oi_build.py <run_notebook> <oi_dir> <out_dir> <n>`
builds pairs from Open Images photos with person-holds/drinks-cup relations using `relcore.py` (identical to the notebook
code); `apply_oi.py <data_dir> review_oi.txt` and `apply_scene2.py` apply the recorded visual review; `sheets.py` and
`spotcheck.py` draw the review and spot-check sheets. See `DATASET.md` for how the labels were reviewed.

---

## 4. Stage 3: full pipeline, evaluation and paper results (`notebooks/relate_cups_hands_v2.ipynb`)

This notebook produces **every result table and figure in the paper**: the alert-rule progression, the graded levels,
the SAM ViT-B vs MobileSAM ablation, the per-stage runtime and the qualitative figures.

### 4.1 Inputs
Drag into the Colab Files panel (`/content`):
- `weights/cup_yolo11s_v1_best.pt`, **renamed to `best.pt`** (or set `CUP_WEIGHTS`).
- `weights/relation_head.pt` (optional; without it the *learned* rows are skipped and everything else runs).
- Your video files (`.mp4` / `.mov`). `VIDEOS = []` processes every video in `/content`. Videos must be upright;
  a phone clip filmed sideways is rotated with `ffmpeg -i in.mov -vf transpose=2 -an out.mp4` (this is how the staged clips were prepared).

The three staged clips of the paper are **not distributed** (they show identifiable people, including a minor; see `DATASET.md`).
To reproduce the evaluation protocol, record your own staged clips and enter their spiking intervals in `GROUND_TRUTH`
(cell 1), in the format of `configs/ground_truth_staged.json`:
```python
GROUND_TRUTH = {"my_clip_01": [(12.0, 15.5)], "my_clip_02": []}   # file name without extension -> list of (start_s, end_s)
GT_TOLERANCE_S = 1.0
```

### 4.2 Settings
Cell 1 holds every threshold; the values used for the paper are already set and also copied in `configs/pipeline_settings_v2.py`.
The most important ones (Table "Parameters" in the paper):

| module | setting | value |
|---|---|---|
| detection | `CUP_CONF`, `CUP_IMGSZ`, `POSE_CONF`, `KPT_CONF` | 0.5, 960, 0.4, 0.3 |
| hand region | `HAND_RADIUS` = `HAND_OFFSET` (x median forearm, last 100 measurements) | 0.33 |
| reach trigger | `DISTANCE_FROM`, `NEAR_CUP_HEIGHTS`, `MIN_EVENT_SECONDS`, `EVENT_GAP_SECONDS` | `cup_edge`, 0.25 cup heights, 0.5 s, 0.3 s |
| incident window | `PRE_SECONDS`, `POST_SECONDS` | 3 s, 3 s |
| ownership | `OWNERSHIP_SECONDS`, `OWNER_VOTES`, `ALERT_GRACE_SECONDS`, `RETIRE_CUP_SECONDS` | 3 s, +3, 1 s, 120 s |
| segmentation | `SAM_WEIGHTS`, `REL_EVERY_SECONDS`, `REL_HOLD_SECONDS` | `mobile_sam.pt` (or `sam_b.pt`), 0.2 s, 0.5 s |
| cup zones | `ZONE_TOP`, `ZONE_BASE` | 0.30, 0.30 of cup height |
| v2 cues | `HOVER_MAX_SPEED`, `HOVER_MIN_SECONDS`, `RIM_MIN_SECONDS` | 1.5 cup h/s, 0.5 s, 0.4 s |
| | `WITHDRAW_SECONDS`, `WITHDRAW_SPEED`, `BODY_SECONDS`, `OWNER_AWAY_FRAC`, `DEST_SECONDS` | 0.6 s, 2.5 cup h/s, 2 s, 0.5, 1 s |
| drink change | `CHANGE_AFTER_SECONDS`, `CHANGE_THRESH` | 1 s, 0.35 |
| scoring | `POINTS` | hover 2, rim touch 1, quick withdrawal 1, owner away 1, hand to own body 1, drink changed 2 |
| levels | `LEVELS` | >= 4 possible spiking, 2-3 watch, 0-1 info |

Relation-rule constants (contact dilation 0.05 h, contact >= 2 %, over >= 25 % of the hand within 1 h above the rim,
holding = cup moves 0.15 h in 0.6 s with follow >= 0.5, drinking = within 0.6 h of the mouth, pushing = slide 0.25 h in 1.5 s with
lift < 0.3 h) are in the `RULES` dictionary of section 3 (`scripts/relation/relcore.py` is the same code).

### 4.3 Run, section by section
Runtime > Run all. Each numbered section and what it gives:

| section | what it does | outputs (in `/content/tracking_out/`) |
|---|---|---|
| 1. Settings | all parameters | |
| (helper cell) | keeps a previous SAM ViT-B run for the comparison in section 11 | `/content/tracking_out_sam_b/` |
| 2. Install | installs `ultralytics==8.3.203`, finds weights and videos | |
| 3. Relation core | SAM masks, pair geometry, rule relations, relation head | |
| 3b. v2 constraints | contact zone on the cup axis, hover vs passing, cue points, levels | |
| 4. Identity / ownership | hand regions, ownership voting, ID registry | |
| 5. Run on each video | detection, tracking, pose, reach trigger, relations, incidents, drink check, timers | `<clip>_tracked.mp4`, `<clip>_alerts.csv`, `<clip>_relations.csv`, `<clip>_distances.csv`, `<clip>_incidents.txt/.csv` + clips, `<clip>_drink_checks.csv`, `<clip>_nohand_motion.csv`, `<clip>_owners.json` (owners + `timing`), `*_alert_*.jpg` mask snapshots |
| 6. Compare the alert rules | caught / missed / false alerts per rule against `GROUND_TRUTH` (+/- 1 s) | `evaluation.csv`, printed table |
| 7. Save | zips the results | `/content/tracking_results.zip` |
| 8. Watch | inline previews | `<clip>_preview.mp4` |
| 9. Levels on video | red / orange / blue banners for possible spiking / watch / info | `<clip>_levels.mp4` |
| 10. Geometry figure | hand disc, forearm, reach distance drawn on a frame (paper Fig. 3) | inline figure |
| 11. SAM comparison | scores and runtime of SAM ViT-B vs MobileSAM (paper Tables "SAM" and "stages") | `sam_score_comparison.csv`, `sam_runtime_comparison.csv` |
| 12. Paper pack | figures, level videos, incident clips and all tables in one zip | `/content/paper_pack.zip` |

To reproduce the SAM ablation: run all with `SAM_WEIGHTS = "sam_b.pt"`, then set `SAM_WEIGHTS = "mobile_sam.pt"` and run all again
(the helper cell keeps the first run). Section 12 lists frame times of the authors' clips in `_shots`; change them to moments of your clips.

### 4.4 Expected outputs (paper run, three staged clips, 3,827 frames, 720p, 30 fps)
`expected_outputs/pipeline/tables.md` holds the full tables. Caught / missed / false alerts:

| rule | caught | missed | false |
|---|---|---|---|
| distance (reach trigger only) | 3 | 0 | 8 |
| rules (relations, v1) | 3 | 0 | 6 |
| rules + drink changed | 2 | 1 | 0 |
| learned head (SAM ViT-B / MobileSAM) | 1 / 0 | 2 / 3 | 0 / 1 |
| **v2 level: possible spiking** | **3** | **0** | **0** |
| v2 level: watch or higher | 3 | 0 | 1 |

(rules: 7 false alerts with SAM ViT-B, 6 with MobileSAM; all other rows are equal for both.)

Runtime (T4, processing loop): SAM ViT-B 5.97 FPS (643 ms per SAM run, 62.8 % of the loop) vs MobileSAM 9.63 FPS
(252 ms per run, 39.6 %), 626 relation runs in total. Timings vary by about +/-10 % between Colab sessions.
`expected_outputs/pipeline/staged_*_incidents.txt` show the plain-language incident summaries the system wrote.

---

## 5. Reproducing each paper element

| paper element | how |
|---|---|
| Detector metrics (Data and setup) | Stage 1, `metrics_summary.txt` |
| Table: alert-rule progression | Stage 3, section 6 (`evaluation.csv`) |
| Table: SAM ViT-B vs MobileSAM | Stage 3 twice + section 11 |
| Table: per-stage runtime | `timing` in `<clip>_owners.json`, totals in section 11 |
| Fig.: reach geometry | Stage 3, section 10 / 12 (`geometry/`) |
| Fig.: SAM masks at alerts | `*_alert_*.jpg` from section 5, collected in section 12 (`masks_*`) |
| Incident text quoted in the paper | `<clip>_incidents.txt` |
| Relation-head scores | Stage 2, `cross_validation.csv` |

## 6. Notes
- All distances are in image pixels normalised by the cup's box height ("cup heights"), so the settings work at any resolution.
- The v2 thresholds were set on the same three staged clips that are reported; the paper states this, and a larger held-out
  staged set is future work.
- In figures, faces of all people were pixelated and blurred before publication.
- Questions: corresponding author (see paper).
