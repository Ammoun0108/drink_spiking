"""Clean the two common Open Images label errors in a built dataset.

1. Bottles labelled as drinks: Open Images "Beer" boxes often cover a beer bottle
   or can. Each one is checked against a COCO detector; if it matches a 'bottle'
   detection better than a 'cup' / 'wine glass' one (IoU >= --bottle-iou) and is bottle-shaped
   (height/width >= --bottle-aspect, so tall labelled pint glasses survive), it is removed.
2. Stacked boxes: the same glass boxed twice (e.g. "Beer" for the drink and
   "Wine glass" for the glass). Pairs with IoU >= --dup-iou, or where the smaller box
   lies almost inside the larger and covers a good share of it, keep only the larger.

Writes a cleaned copy of the dataset, changes.csv (one row per removed box), and
previews of every changed image (red = removed, green = kept).

    python clean_openimages.py --dataset bar_cups_v0 --out bar_cups_v1 \
        --boxes-csv work/openimages/cache/*_boxes.csv work/openimages_train/cache/train_boxes.csv
"""
import argparse
import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BEER = '/m/01599'


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / max(area(a) + area(b) - inter, 1e-9)


def duplicate(a, b, dup_iou, contained=0.85, min_share=0.4):
    if iou(a, b) >= dup_iou:
        return True
    area = lambda r: max((r[2] - r[0]) * (r[3] - r[1]), 1e-9)
    small, big = (a, b) if area(a) <= area(b) else (b, a)
    x1, y1 = max(small[0], big[0]), max(small[1], big[1]); x2, y2 = min(small[2], big[2]), min(small[3], big[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / area(small) >= contained and area(small) / area(big) >= min_share


def to_xyxy(line):
    _, cx, cy, w, h = map(float, line.split())
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--boxes-csv', nargs='+', required=True, type=Path, help='Open Images box CSVs (fetch cache)')
    p.add_argument('--model', default='yolo11l.pt')
    p.add_argument('--imgsz', type=int, default=1024)
    p.add_argument('--bottle-iou', type=float, default=0.5)
    p.add_argument('--bottle-aspect', type=float, default=2.3)
    p.add_argument('--dup-iou', type=float, default=0.6)
    p.add_argument('--device', default=None)
    args = p.parse_args()

    beer = defaultdict(list)  # image id -> YOLO boxes (cx, cy, w, h) that came from a "Beer" label
    for path in args.boxes_csv:
        with open(path) as f:
            for r in csv.DictReader(f):
                if r['LabelName'] == BEER:
                    x1, x2, y1, y2 = (float(r[k]) for k in ('XMin', 'XMax', 'YMin', 'YMax'))
                    beer[r['ImageID']].append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))

    if args.out.exists():
        shutil.rmtree(args.out)
    shutil.copytree(args.dataset, args.out)
    model = YOLO(args.model)
    names = model.names
    bottle = {i for i, n in names.items() if n == 'bottle'}
    vessel = {i for i, n in names.items() if n in ('cup', 'wine glass')}
    changes, stats = [], Counter()

    labels = sorted((args.out / 'labels').rglob('*.txt'))
    for n, label in enumerate(labels):
        lines = [l for l in label.read_text().splitlines() if l.strip()]
        stats['boxes_before'] += len(lines)
        boxes = [to_xyxy(l) for l in lines]
        keys = [tuple(float(v) for v in l.split()[1:]) for l in lines]
        drop = {}
        beer_idx = [i for i, k in enumerate(keys)
                    if any(max(abs(a - b) for a, b in zip(k, ref)) < 2e-4 for ref in beer.get(label.stem, ()))]
        image = next((args.out / 'images' / label.parent.name).glob(label.stem + '.*'))
        if beer_idx:
            stats['images_checked'] += 1
            r = model.predict(str(image), imgsz=args.imgsz, conf=0.25, device=args.device, verbose=False)[0]
            h, w = r.orig_shape
            det = [(tuple(b / np.array([w, h, w, h])), int(c)) for b, c in
                   zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())]
            for i in beer_idx:
                b_iou = max((iou(boxes[i], d) for d, c in det if c in bottle), default=0)
                v_iou = max((iou(boxes[i], d) for d, c in det if c in vessel), default=0)
                aspect = (boxes[i][3] - boxes[i][1]) * h / max((boxes[i][2] - boxes[i][0]) * w, 1e-9)
                if b_iou >= args.bottle_iou and b_iou > v_iou and aspect >= args.bottle_aspect:
                    drop[i] = 'beer box is a bottle'
        order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
        kept = []
        for i in order:
            if i in drop:
                continue
            if any(duplicate(boxes[i], boxes[j], args.dup_iou) for j in kept):
                drop[i] = 'duplicate of a larger box'
            else:
                kept.append(i)
        if drop:
            label.write_text(''.join(lines[i] + '\n' for i in range(len(lines)) if i not in drop))
            img = cv2.imread(str(image)); ih, iw = img.shape[:2]
            for i, b in enumerate(boxes):
                color = (0, 0, 230) if i in drop else (60, 200, 60)
                cv2.rectangle(img, (int(b[0] * iw), int(b[1] * ih)), (int(b[2] * iw), int(b[3] * ih)), color, 3)
            dst = args.out.parent / f'{args.out.name}_changes' / f'{label.stem}.jpg'
            dst.parent.mkdir(parents=True, exist_ok=True)
            scale = min(1.0, 900 / max(ih, iw))
            cv2.imwrite(str(dst), cv2.resize(img, (round(iw * scale), round(ih * scale))), [cv2.IMWRITE_JPEG_QUALITY, 82])
            for i, reason in drop.items():
                changes.append({'image': f'{label.parent.name}/{label.stem}', 'box': lines[i], 'reason': reason})
                stats[reason] += 1
        stats['boxes_after'] += len(lines) - len(drop)
        stats['empty_after'] += len(lines) == len(drop)
        if (n + 1) % 500 == 0:
            print(f'{n + 1}/{len(labels)} {dict(stats)}')

    with open(args.out / 'changes.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'box', 'reason'])
        writer.writeheader()
        writer.writerows(changes)
    print('Done:', dict(stats))


if __name__ == '__main__':
    main()
