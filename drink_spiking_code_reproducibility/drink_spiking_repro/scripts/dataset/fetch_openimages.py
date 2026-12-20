"""Optional: pull drinking-vessel images with existing boxes from Open Images V7.

Open Images annotations are CC BY 4.0 and the images are Flickr photos listed as
CC BY 2.0. Each image's author and licence are saved in attribution.csv; keep
it with the dataset.

The output is laid out like step 1 + step 2, so the images go through the same
review (step 3 -> fix in CVAT -> step 4) as your video frames:
  <out>/images/oi/<id>.jpg
  <out>/prelabel/labels/oi/<id>.txt     Open Images boxes, class 0 = cup
  <out>/prelabel/predictions.csv        video_id = ext_oi_<id> (always train in step 4)

Open Images is not exhaustively labelled: other glasses in the same photo are
often unboxed, which teaches the model to ignore real cups. Review every image
before training on it. Images that contain a "group" box for these classes
(one box around several glasses) are skipped.

    python fetch_openimages.py --out work/openimages --max-images 500
    python 03_select_batch.py --images work/openimages/images \
        --prelabel work/openimages/prelabel --out work/batches/oi_01 --n 200
"""
import argparse
import csv
import hashlib
import io
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

BASE = 'https://storage.googleapis.com/openimages/'
BOXES = {'validation': BASE + 'v5/validation-annotations-bbox.csv',
         'test': BASE + 'v5/test-annotations-bbox.csv',
         'train': BASE + 'v6/oidv6-train-annotations-bbox.csv'}  # 2.3 GB
META = {'validation': BASE + '2018_04/validation/validation-images-with-rotation.csv',
        'test': BASE + '2018_04/test/test-images-with-rotation.csv',
        'train': BASE + 'v6/oidv6-train-images-with-labels-with-rotation.csv'}  # 2.7 GB
IMAGE_URL = 'https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg'
# 'Beer' and 'Drink' boxes sometimes cover bottles or cans; check them during review.
CLASSES = {'/m/09tvcd': 'Wine glass', '/m/02jvh9': 'Mug', '/m/02p5f1q': 'Coffee cup',
           '/m/024g6': 'Cocktail', '/m/01599': 'Beer'}


def fetch_csv(url, cache, keep):
    """Stream a (possibly multi-GB) CSV once and cache only the rows `keep` accepts."""
    if not cache.exists():
        print(f'streaming {url}')
        tmp = cache.with_suffix('.part')
        with urllib.request.urlopen(url) as r, open(tmp, 'w', newline='') as out:
            reader = csv.DictReader(io.TextIOWrapper(r, encoding='utf-8', newline=''))
            writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(row for row in reader if keep(row))
        tmp.rename(cache)
    with open(cache, newline='') as f:
        yield from csv.DictReader(f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--splits', nargs='+', default=['validation', 'test'], choices=list(BOXES),
                   help='"train" streams ~5 GB of CSVs (only matching rows are kept on disk); validation+test ~160 MB')
    p.add_argument('--max-images', type=int, default=500)
    p.add_argument('--min-boxes', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    cache = args.out / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    boxes, grouped, split_of = defaultdict(list), set(), {}
    for split in args.splits:
        for r in fetch_csv(BOXES[split], cache / f'{split}_boxes.csv', lambda r: r['LabelName'] in CLASSES):
            if r['LabelName'] not in CLASSES:
                continue
            if r['IsGroupOf'] == '1':
                grouped.add(r['ImageID'])
            boxes[r['ImageID']].append(r)
            split_of[r['ImageID']] = split
    ids = sorted(i for i, b in boxes.items() if i not in grouped and len(b) >= args.min_boxes)
    random.Random(args.seed).shuffle(ids)
    ids = set(ids[:args.max_images])
    print(f'{len(boxes)} images have target boxes, {len(grouped)} skipped for group boxes, taking {len(ids)}')

    meta = {}
    for split in args.splits:
        for r in fetch_csv(META[split], cache / f'{split}_meta_{hashlib.md5("".join(sorted(ids)).encode()).hexdigest()[:8]}.csv', lambda r: r['ImageID'] in ids):
            if r['ImageID'] in ids:
                meta[r['ImageID']] = r

    img_dir = args.out / 'images' / 'oi'
    lbl_dir = args.out / 'prelabel' / 'labels' / 'oi'
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    preds, attribution = [], []
    for n, i in enumerate(sorted(ids)):
        dst = img_dir / f'{i}.jpg'
        if not dst.exists():
            try:
                urllib.request.urlretrieve(IMAGE_URL.format(split=split_of[i], id=i), dst)
            except Exception as e:
                print(f'skip {i}: {e}')
                continue
        lines = []
        for b in boxes[i]:
            x1, x2, y1, y2 = (float(b[k]) for k in ('XMin', 'XMax', 'YMin', 'YMax'))
            lines.append(f'0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}')
        (lbl_dir / f'{i}.txt').write_text('\n'.join(lines) + '\n')
        preds.append({'image': f'oi/{i}.jpg', 'video_id': f'ext_oi_{i}', 'decision': 'cup',
                      'n_boxes': len(lines), 'max_score': 1.0, 'uncertainty': 0})
        m = meta.get(i, {})
        attribution.append({'image': f'oi/{i}.jpg', 'source': 'Open Images V7',
                            'classes': ';'.join(sorted({CLASSES[b['LabelName']] for b in boxes[i]})),
                            'license': m.get('License', ''), 'author': m.get('Author', ''),
                            'original_url': m.get('OriginalLandingURL', '')})
        if (n + 1) % 100 == 0:
            print(f'{n + 1}/{len(ids)}')

    for path, rows in ((args.out / 'prelabel' / 'predictions.csv', preds), (args.out / 'attribution.csv', attribution)):
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'Saved {len(preds)} images -> {args.out}')


if __name__ == '__main__':
    main()
