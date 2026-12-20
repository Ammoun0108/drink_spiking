"""Step 2: drop frames without cups and write pre-annotations for the rest.

Runs one or more detectors on every frame, fuses their boxes into a single
'cup' class, and decides per frame:
  cup            at least one fused box scored >= --keep-conf  -> kept, pre-labelled
  negative       no cup, but randomly kept (--negatives) as a background image
  dropped        no cup

Detector specs (repeatable --detector):
  coco:yolo11x.pt                COCO model; uses classes 'cup' and 'wine glass'
                                 (add --coco-bottles to also take 'bottle')
  world:yolov8x-worldv2.pt       YOLO-World open-vocabulary model, prompted with --prompts
  custom:runs/detect/train/weights/best.pt
                                 your fine-tuned model; every class is treated as cup

--existing-labels adds boxes you already have (e.g. Open Images ground truth, or
a previous round) as one more detector with score 1.0, so model boxes only fill
in what they miss.

Outputs in --out:
  labels/<video_id>/<frame>.txt  YOLO-format pre-labels (class 0 = cup)
  predictions.csv                one row per frame with scores and an uncertainty value

    python 02_prefilter_and_prelabel.py --images work/frames --out work/prelabel \
        --detector coco:yolo11x.pt --detector world:yolov8x-worldv2.pt
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
DEFAULT_PROMPTS = ['cup', 'drinking glass', 'wine glass', 'beer glass', 'pint glass', 'cocktail glass',
                   'shot glass', 'tumbler', 'mug', 'plastic cup']


def load_detector(spec, prompts, coco_bottles):
    kind, weights = spec.split(':', 1)
    if kind == 'coco':
        model = YOLO(weights)
        wanted = {'cup', 'wine glass'} | ({'bottle'} if coco_bottles else set())
        keep = {i for i, n in model.names.items() if n in wanted}
        assert keep, f'{weights} has none of {wanted}'
    elif kind == 'world':
        from ultralytics import YOLOWorld
        model = YOLOWorld(weights)
        model.set_classes(prompts)
        keep = None
    elif kind == 'custom':
        model, keep = YOLO(weights), None
    else:
        raise SystemExit(f'Unknown detector kind {kind!r}; use coco:, world: or custom:')
    return spec, model, keep


def iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area(box) + area(boxes) - inter, 1e-9)


def same_object(inner, outer, contained=0.8, min_share=0.25):
    x1, y1 = np.maximum(inner[:2], outer[:2]); x2, y2 = np.minimum(inner[2:], outer[2:])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = lambda b: max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area(inner) >= contained and area(inner) / area(outer) >= min_share


def fuse(dets, n_models, iou_thr, trusted=None):
    """Weighted box fusion across detectors. dets: list of (xyxy, score, model_index).

    Boxes from the `trusted` source (existing labels) each seed their own cluster and keep
    their exact coordinates; model boxes only join them or form new clusters. A model box
    that sits inside a trusted box and covers a good part of it is the same object drawn
    tighter or looser (e.g. with or without the garnish), so it joins too.
    """
    seeds = [d for d in dets if d[2] == trusted]
    rest = sorted((d for d in dets if d[2] != trusted), key=lambda d: -d[1])
    clusters = [{'box': box, 'members': [(box, score, m)], 'fixed': True} for box, score, m in seeds]
    for box, score, m in rest:
        if clusters:
            overlaps = iou(box, np.array([c['box'] for c in clusters]))
            j = int(overlaps.argmax())
            if overlaps[j] < iou_thr:
                for k, c in enumerate(clusters):
                    if c['fixed'] and same_object(box, c['box']):
                        j, overlaps[j] = k, 1.0
                        break
            if overlaps[j] >= iou_thr:
                c = clusters[j]
                c['members'].append((box, score, m))
                if not c['fixed']:
                    w = np.array([s for _, s, _ in c['members']])
                    c['box'] = (np.array([b for b, _, _ in c['members']]) * w[:, None]).sum(0) / w.sum()
                continue
        clusters.append({'box': box, 'members': [(box, score, m)], 'fixed': False})
    fused = []
    for c in clusters:
        models = {m for _, _, m in c['members']}
        best = {m: max(s for _, s, mm in c['members'] if mm == m) for m in models}
        # Average over all detectors, so a box only one detector sees is down-weighted.
        score = sum(best.values()) / n_models
        fused.append((c['box'], float(score), len(models), max(best.values())))
    return fused


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', required=True, type=Path, help='frames folder from step 1 (or any image folder)')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--detector', action='append', required=True)
    p.add_argument('--existing-labels', type=Path, help='folder of YOLO .txt files mirroring --images')
    p.add_argument('--prompts', nargs='+', default=DEFAULT_PROMPTS)
    p.add_argument('--coco-bottles', action='store_true')
    p.add_argument('--imgsz', type=int, default=1280, help='large size helps small, far-away glasses')
    p.add_argument('--det-conf', type=float, default=0.05, help='raw per-detector threshold (keep low)')
    p.add_argument('--keep-conf', type=float, default=0.25, help='fused score needed to call a frame "has cup"')
    p.add_argument('--label-conf', type=float, default=0.30, help='fused score needed to write a pre-label box')
    p.add_argument('--fuse-iou', type=float, default=0.55)
    p.add_argument('--negatives', type=float, default=0.05, help='fraction of no-cup frames kept as background')
    p.add_argument('--device', default=None, help='e.g. 0 for GPU, cpu')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    images = sorted(i for i in args.images.rglob('*') if i.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f'No images in {args.images}')
    detectors = [load_detector(s, args.prompts, args.coco_bottles) for s in args.detector]
    n_sources = len(detectors) + bool(args.existing_labels)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, counts = [], {'cup': 0, 'negative': 0, 'dropped': 0}

    for n, img in enumerate(images):
        rel = img.relative_to(args.images)
        vid = rel.parts[0] if len(rel.parts) > 1 else img.stem
        dets, shape = [], None
        frame = cv2.imread(str(img))
        if frame is None or frame.size == 0:
            print(f'skipping unreadable image {rel}')
            continue
        try:
            results = [model.predict(frame, imgsz=args.imgsz, conf=args.det_conf, device=args.device, verbose=False)[0]
                       for _, model, _ in detectors]
        except Exception as e:
            print(f'skipping {rel}: {e}')
            continue
        for m, ((_, _, keep), r) in enumerate(zip(detectors, results)):
            shape = r.orig_shape
            for box, score, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                       r.boxes.cls.cpu().numpy().astype(int)):
                if keep is None or cls in keep:
                    dets.append((box, float(score), m))
        if args.existing_labels:
            known = args.existing_labels / rel.with_suffix('.txt')
            h, w = shape
            for line in (known.read_text().splitlines() if known.exists() else []):
                if line.strip():
                    _, cx, cy, bw, bh = map(float, line.split())
                    box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
                    dets.append((box, 1.0, len(detectors)))
        fused = fuse(dets, n_sources, args.fuse_iou, trusted=len(detectors)) if dets else []
        max_score = max((f[1] for f in fused), default=0.0)
        # Uncertainty: boxes in the grey zone, plus boxes only some detectors agree on.
        grey = sum(0.15 <= f[1] < 0.6 for f in fused)
        disagree = sum(f[2] < n_sources and f[3] >= 0.3 for f in fused)
        if max_score >= args.keep_conf:
            decision = 'cup'
        elif random.random() < args.negatives:
            decision = 'negative'
        else:
            decision = 'dropped'
        counts[decision] += 1
        boxes = [f for f in fused if f[1] >= args.label_conf] if decision == 'cup' else []
        if decision != 'dropped':
            h, w = shape
            label = args.out / 'labels' / rel.with_suffix('.txt')
            label.parent.mkdir(parents=True, exist_ok=True)
            with open(label, 'w') as f:
                for box, score, _, _ in boxes:
                    x1, y1, x2, y2 = np.clip(box, 0, [w, h, w, h])
                    f.write(f'0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} '
                            f'{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n')
        rows.append({'image': str(rel), 'video_id': vid, 'decision': decision, 'n_boxes': len(boxes),
                     'max_score': round(max_score, 3), 'uncertainty': grey + disagree})
        if (n + 1) % 100 == 0:
            print(f'{n + 1}/{len(images)} {counts}')

    with open(args.out / 'predictions.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Done: {counts} -> {args.out}')


if __name__ == '__main__':
    main()
