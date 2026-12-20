"""Step 3: pick the next batch of frames to check by hand and package it for a labelling tool.

Half of the batch is the most uncertain frames (detectors disagree or score in the
grey zone), half is spread evenly across videos so every scene is represented.
Frames already in an earlier batch are skipped. A per-video cap stops one long
video from dominating.

Outputs in --out (e.g. work/batches/batch_01):
  images/                     the selected frames
  manifest.csv                image name, original path and video id (used by step 4)
  cvat_prelabels_yolo.zip     import into a CVAT task as "YOLO 1.1" after uploading images/
  labelstudio_tasks.json      Label Studio tasks with the pre-labels as predictions

    python 03_select_batch.py --images work/frames --prelabel work/prelabel \
        --out work/batches/batch_01 --n 300

--auto-accept skips the human check: it takes every remaining frame (unless --n
is given) and copies the pre-labels straight into verified/. Use it for a fast
first dataset, then spot-check and correct over time.
"""
import argparse
import csv
import json
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image


def already_batched(batches_root):
    seen = set()
    for m in batches_root.glob('*/manifest.csv'):
        with open(m) as f:
            seen |= {r['source'] for r in csv.DictReader(f)}
    return seen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', required=True, type=Path)
    p.add_argument('--prelabel', required=True, type=Path, help='output folder of step 2')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--n', type=int, default=None, help='batch size (default 300, or everything with --auto-accept)')
    p.add_argument('--auto-accept', action='store_true', help='copy pre-labels to verified/ without review')
    p.add_argument('--uncertain-share', type=float, default=0.5)
    p.add_argument('--negative-share', type=float, default=0.05)
    p.add_argument('--per-video-cap', type=float, default=0.15, help='max share of the batch from one video')
    p.add_argument('--ls-prefix', default='/data/local-files/?d=',
                   help='URL prefix Label Studio uses to serve the images folder')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    if args.n is None:
        args.n = 10 ** 9 if args.auto_accept else 300
    with open(args.prelabel / 'predictions.csv') as f:
        rows = [r for r in csv.DictReader(f) if r['decision'] in ('cup', 'negative')]
    seen = already_batched(args.out.parent)
    rows = [r for r in rows if r['image'] not in seen]
    if not rows:
        raise SystemExit('Nothing left to select.')
    cap = max(1, int(args.n * args.per_video_cap))
    per_video, chosen = defaultdict(int), []

    def take(r):
        if r not in chosen and per_video[r['video_id']] < cap and len(chosen) < args.n:
            chosen.append(r)
            per_video[r['video_id']] += 1

    negatives = [r for r in rows if r['decision'] == 'negative']
    cups = [r for r in rows if r['decision'] == 'cup']
    for r in random.sample(negatives, min(len(negatives), int(args.n * args.negative_share))):
        take(r)
    for r in sorted(cups, key=lambda r: -int(r['uncertainty']))[:int(args.n * args.uncertain_share)]:
        if int(r['uncertainty']) > 0:
            take(r)
    by_video = defaultdict(list)
    for r in cups:
        by_video[r['video_id']].append(r)
    for v in by_video.values():
        random.shuffle(v)
    while len(chosen) < args.n and any(by_video.values()):
        for v in list(by_video):
            if by_video[v]:
                take(by_video[v].pop())
            if not by_video[v]:
                del by_video[v]

    img_dir = args.out / 'images'
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest, tasks = [], []
    zpath = args.out / 'cvat_prelabels_yolo.zip'
    with zipfile.ZipFile(zpath, 'w') as z:
        z.writestr('obj.names', 'cup\n')
        z.writestr('obj.data', 'classes = 1\nnames = obj.names\ntrain = train.txt\n')
        train_list = []
        for r in chosen:
            src = args.images / r['image']
            name = Path(r['image']).name
            shutil.copy2(src, img_dir / name)
            label = args.prelabel / 'labels' / Path(r['image']).with_suffix('.txt')
            text = label.read_text() if label.exists() else ''
            z.writestr(f'obj_train_data/{Path(name).with_suffix(".txt")}', text)
            if args.auto_accept:
                (args.out / 'verified').mkdir(exist_ok=True)
                (args.out / 'verified' / Path(name).with_suffix('.txt')).write_text(text)
            train_list.append(f'obj_train_data/{name}')
            manifest.append({'name': name, 'source': r['image'], 'video_id': r['video_id'],
                             'prelabel_boxes': r['n_boxes'], 'uncertainty': r['uncertainty']})
            w, h = Image.open(src).size
            results = []
            for k, line in enumerate(text.split('\n')):
                if not line.strip():
                    continue
                _, cx, cy, bw, bh = map(float, line.split())
                results.append({'id': f'{k}', 'from_name': 'label', 'to_name': 'image', 'type': 'rectanglelabels',
                                'original_width': w, 'original_height': h,
                                'value': {'x': (cx - bw / 2) * 100, 'y': (cy - bh / 2) * 100,
                                          'width': bw * 100, 'height': bh * 100, 'rectanglelabels': ['cup']}})
            tasks.append({'data': {'image': f'{args.ls_prefix}{args.out.name}/images/{name}'},
                          'predictions': [{'model_version': 'prelabel', 'result': results}]})
        z.writestr('train.txt', '\n'.join(train_list) + '\n')

    with open(args.out / 'manifest.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (args.out / 'labelstudio_tasks.json').write_text(json.dumps(tasks, indent=1))
    print(f'Selected {len(chosen)} frames from {sum(v > 0 for v in per_video.values())} videos -> {args.out}')


if __name__ == '__main__':
    main()
