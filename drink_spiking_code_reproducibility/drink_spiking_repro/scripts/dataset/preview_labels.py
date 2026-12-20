"""Draw the labels onto copies of the images so you can check them by eye.

    python preview_labels.py --dataset dataset --out preview [--reference work/openimages/prelabel/labels]

Writes <out>/<split>/<image>.jpg, downscaled to --max-side. With --reference
(folders of earlier YOLO labels, e.g. Open Images' own boxes), boxes that match
a reference box exactly are drawn green and all other boxes orange, so you can
see what the auto-annotation added. Without it every box is green.
"""
import argparse
from pathlib import Path

import cv2

GREEN, ORANGE = (60, 200, 60), (0, 140, 255)


def read_boxes(path):
    if path is None or not path.exists():
        return []
    return [tuple(round(float(v), 4) for v in line.split()[1:]) for line in path.read_text().splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--reference', nargs='*', type=Path, default=[])
    p.add_argument('--max-side', type=int, default=900)
    args = p.parse_args()

    reference = {}
    for root in args.reference:
        for f in root.rglob('*.txt'):
            reference[f.stem] = f
    counts = {'images': 0, 'kept': 0, 'added': 0}
    for label in sorted((args.dataset / 'labels').rglob('*.txt')):
        split = label.parent.name
        image = next((args.dataset / 'images' / split).glob(label.stem + '.*'), None)
        img = cv2.imread(str(image)) if image else None
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = min(1.0, args.max_side / max(h, w))
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        known = set(read_boxes(reference.get(label.stem)))
        added = 0
        for cx, cy, bw, bh in read_boxes(label):
            original = (cx, cy, bw, bh) in known or not args.reference
            added += not original
            p1 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
            p2 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
            cv2.rectangle(img, p1, p2, GREEN if original else ORANGE, 3 if original else 2)
        n = len(read_boxes(label))
        text = f'{n} cups' + (f' ({added} added)' if added else '')
        cv2.rectangle(img, (0, 0), (12 + 11 * len(text), 30), (0, 0, 0), -1)
        cv2.putText(img, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        dst = args.out / split / f'{label.stem}.jpg'
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        counts['images'] += 1
        counts['kept'] += n - added
        counts['added'] += added
    print(f'{counts["images"]} previews, {counts["kept"]} reference boxes, {counts["added"]} added boxes -> {args.out}')


if __name__ == '__main__':
    main()
