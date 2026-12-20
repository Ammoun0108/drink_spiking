# Dataset access, preprocessing and splits

The paper uses four kinds of data. The table says what each one is, where to get it, and what this package contains.

| # | dataset | used for | availability | in this package |
|---|---|---|---|---|
| 1 | **Open Images**, full dataset (all train / validation / test splits searched; cup-class photos kept as `bar_cups_v1`) | detector training | public, CC BY 2.0 images, CC BY 4.0 annotations | labels + exact image list + download script (`data/bar_cups_v1_labels.zip`) |
| 2 | **Annotated bar videos** (6 CVAT tasks) | detector training, validation and test | not redistributed (see below) | per-frame split manifest with box counts (`configs/split_manifest.csv`) |
| 3 | **Relation dataset** (Open Images + Scene2 hand-cup pairs) | relation head training | released here | complete (`data/relation_dataset.zip`) |
| 4 | **Staged spiking clips** A, B, C | pipeline evaluation (all alert, level and runtime results) | not released (privacy) | ground-truth intervals (`configs/ground_truth_staged.json`), system outputs (`expected_outputs/pipeline/`) |

---

## 1. Open Images (full dataset) -> cup photos (`bar_cups_v1`)

**Citation**: A. Kuznetsova *et al.*, "The Open Images Dataset V4," *IJCV*, vol. 128, pp. 1956-1981, 2020.
Site: https://storage.googleapis.com/openimages/web/index.html

**Get it**:
```bash
unzip data/bar_cups_v1_labels.zip
python bar_cups_v1/get_images.py      # 6,728 photos, about 1.7 GB, from the public bucket open-images-dataset.s3.amazonaws.com
```
`get_images.py` needs only Python 3. It checks every file's size against `image_urls.csv`, so you get byte-identical photos,
and you can run it again to resume. The detector notebook runs it automatically when you give it the labels zip.

**How it was built** (`scripts/dataset/fetch_openimages.py`, `02_prefilter_and_prelabel.py`, `clean_openimages.py`):
1. The full Open Images dataset (about 9 million images; all of its train, validation and test splits and their box annotations) was
   searched for photos with boxes of the drinking-vessel classes *Wine glass, Mug, Coffee cup, Cocktail* or *Beer*.
   Photos with "group" boxes (one box over several glasses) were left out.
2. All Open Images boxes of those classes were kept exactly as drawn and mapped to the single class `cup`.
3. A COCO-pretrained YOLO11l (classes *cup* and *wine glass*, 1024 px) added glasses that the original boxes missed, when its
   score was at least about 0.6 and the box did not match an existing one. This gave v0: 17,206 boxes.
4. v1 cleaning (`clean_openimages.py`, all removals listed in `changes.csv`) removed 2,594 boxes:
   1,033 *Beer* boxes that a COCO detector matched to a bottle and that are bottle-shaped (height/width >= 2.3), and
   1,561 stacked duplicates (the same glass boxed twice; the larger box was kept). **Result: 6,728 photos, 14,612 boxes**;
   249 photos have no box left and stay as background images.

**Licence**: images are CC BY 2.0 (author of each photo in `attribution.csv`; keep it with the data); annotations are CC BY 4.0 (Google).

**Known label noise**: some Open Images *Beer* boxes cover a bottle or can; a few very tall beer glasses were removed by the cleaning;
boxes may include garnish on the rim. The labels were checked by spot checks, not photo by photo.

## 2. Annotated bar videos (CVAT)

Six bar-scene videos were annotated frame by frame in CVAT (label `drink`, mapped to `cup`; other labels dropped) and exported
in *Ultralytics YOLO Detection 1.0* format. CVAT task IDs: 2695068, 2695116, 2695158, 2723271, 2723303, 2723414.
Task 2695158 is the authors' own recording *Scene2* (223 frames, 2160x4096, four drinks in two overlapping pairs).

These videos are **not redistributed**: they show identifiable people, and redistribution rights for all of the footage have not
been cleared. Researchers who want to replicate the detector on the same videos can
contact the corresponding author. Without them, the detector can be trained on Open Images alone or on any CVAT export in the
same format; the evaluation protocol is unchanged.

**Custom split (by video, never by frame)**, from `configs/split_manifest.csv`:

| split | source | images | boxes |
|---|---|---|---|
| train | Open Images (`bar_cups_v1`, all of its train/val/test photos) | 6,728 | 14,612 |
| train | cvat_task_2695116 | 59 | 298 |
| train | cvat_task_2695158 (Scene2) | 75 | 300 |
| train | cvat_task_2723271 | 342 | 684 |
| train | cvat_task_2723303 | 90 | 270 |
| **val** | cvat_task_2723414 (busy bar, 6 drinks per frame) | 471 | 2,826 |
| **test** | cvat_task_2695068 (1 drink per frame) | 336 | 336 |

**Preprocessing**: CVAT exports every frame (25-30 fps, near-identical neighbours), so only every 3rd frame of the *training*
videos is used (`TRAIN_FRAME_STRIDE = 3`); validation and test videos keep every frame. Splitting by whole video prevents
near-duplicate frames from leaking between splits. Open Images photos always go to train. Training used 960 px input with
Ultralytics' default augmentation (mosaic, HSV jitter, horizontal flips).

## 3. Relation dataset (`data/relation_dataset.zip`)

Each row of `pairs.csv` is one hand-cup pair in one photo or video frame; `features.npz` holds the 256-d SAM ViT-B mask features of
every object, so no images are needed to train. `open_images_sources.txt` gives the source link of every photo.

| source | none | holding | drinking | over | touching | skip |
|---|---|---|---|---|---|---|
| Open Images (300 photos with person-holds / person-drinks-cup relations, V6 visual relationships) | 931 | 270 | 102 | 22 | 8 | 199 |
| Scene2 (authors' own video) | 497 | 0 | 0 | 0 | 0 | 187 |

**How the labels were made**: (1) geometric pre-labels from the same rules the pipeline uses (`scripts/relation/relcore.py`:
contact, cup motion, mouth distance, hand over the opening) on SAM masks and YOLO11 pose keypoints; (2) every pair with the hand within
0.15 cup heights of the cup, or a rule firing, or an Open Images holds/drinks relation, was checked visually by an AI assistant and
corrected or marked `skip` (Open Images: 906 checked, 425 changed, 199 skipped; the recorded decisions are in
`scripts/relation/review_oi.txt` and `apply_scene2.py`); (3) pairs with the hand far from the cup were labelled `none` automatically.
The `reviewed` column records what happened to each row. A human spot-check sheet (`spot_check.jpg`, `spot_check.csv`, 30 random
reviewed pairs) is included. These are therefore machine-made, AI-reviewed labels, which the paper reports as such.

Open Images photos: CC BY 2.0; Open Images relationship annotations: CC BY 4.0. Scene2 features are released by the authors.

## 4. Staged spiking clips (evaluation)

Three clips were staged at a table with a fixed smartphone camera; they are the data behind every alert, level and runtime result.

| clip | length | frames | spiking act (s) | harmless acts (s) | ambiguous (s) |
|---|---|---|---|---|---|
| staged_A_66s | 66 s | 1,998 | 55-58.5 | push 6-8.5, push 30-33, owner touches own cup 39-41, hand passes over toward a face ~44 | 37-39, 49-54 |
| staged_B_13s | 13 s | 394 | 3.5-6.2 | none | none |
| staged_C_48s | 48 s | 1,435 | 35-41 | hand to face, above but not at the rim, 20.5-24 | none |

**Preprocessing**: the original phone videos were filmed sideways and were rotated upright with `ffmpeg -vf transpose=2`
(clip C was already upright); audio was removed; clip A had a cup-swap segment cut out by the authors. Clips are 720p at 30 fps.

**Scoring protocol**: an incident (or alert) that overlaps a spiking interval within +/- 1 s counts as *caught*; an alert that
overlaps no spiking interval is a *false alert*; harmless and ambiguous intervals are not scored as hits but are used to explain
false alerts. The code is in section 6 of `notebooks/relate_cups_hands_v2.ipynb`.

**Why the clips are not released**: they show identifiable people, including a minor. They were recorded with consent for research
use; figures in the paper show only frames with all faces pixelated and blurred. The exact intervals, the system's incident
summaries (`expected_outputs/pipeline/*_incidents.txt`) and all result tables are released instead, and the protocol can be
repeated on any new staged recording by filling in `GROUND_TRUTH`.

## 5. Data not used for training on purpose
- A Pexels stock clip was used only for qualitative inference tests (Pexels terms do not allow building ML datasets).
- Getty Images content was never used (its licence forbids ML training).
