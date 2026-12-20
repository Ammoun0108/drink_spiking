"""Step 4: assemble human-verified batches into a YOLO dataset with a leak-free split.

For each batch folder, put the corrected labels exported from your tool in
<batch>/verified/ (one YOLO .txt per image; CVAT "YOLO 1.1" export -> the
contents of obj_train_data/). Frames with no verified label file are left out,
so a half-finished batch is safe to include. An empty .txt is a valid
"no cup in this frame" label.

Splits are assigned per source video from a hash of its id, so a video never
moves between splits as the dataset grows, and frames of one scene never leak
across train/val/test. Pin specific videos (e.g. your own staged recordings)
to the test split with --test-videos.

Images from public datasets (video ids starting with "ext_", e.g. from
fetch_openimages.py) go to train, so val/test stay pure bar footage. With
--split-external they are split like everything else (useful before you have
any video of your own).

    python 04_build_dataset.py --batches work/batches --out dataset \
        --test-videos staged_table_01
"""
import argparse
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path


def split_for(video_id, val, test, pinned, split_external=False):
    if video_id in pinned:
        return 'test'
    if video_id.startswith('ext_') and not split_external:
        return 'train'
    bucket = int(hashlib.md5(video_id.encode()).hexdigest(), 16) % 1000 / 1000
    return 'test' if bucket < test else 'val' if bucket < test + val else 'train'


def check_label(path):
    for line in path.read_text().splitlines():
        if line.strip():
            parts = line.split()
            assert len(parts) == 5 and parts[0] == '0', f'{path}: expected "0 cx cy w h", got {line!r}'
            assert all(0 <= float(v) <= 1 for v in parts[1:]), f'{path}: coordinates must be normalised'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--batches', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--val', type=float, default=0.15)
    p.add_argument('--test', type=float, default=0.15)
    p.add_argument('--test-videos', nargs='*', default=[])
    p.add_argument('--split-external', action='store_true')
    args = p.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    counts, videos, boxes = Counter(), {}, Counter()
    for manifest in sorted(args.batches.glob('*/manifest.csv')):
        batch = manifest.parent
        with open(manifest) as f:
            for r in csv.DictReader(f):
                label = batch / 'verified' / Path(r['name']).with_suffix('.txt')
                if not label.exists():
                    counts['unverified'] += 1
                    continue
                check_label(label)
                split = split_for(r['video_id'], args.val, args.test, set(args.test_videos), args.split_external)
                videos[r['video_id']] = split
                for kind, src in (('images', batch / 'images' / r['name']), ('labels', label)):
                    dst = args.out / kind / split / src.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                counts[split] += 1
                boxes[split] += sum(1 for line in label.read_text().splitlines() if line.strip())
    if not any(counts[s] for s in ('train', 'val', 'test')):
        raise SystemExit('No verified labels found. Put corrected .txt files in <batch>/verified/.')

    (args.out / 'data.yaml').write_text(
        '# no "path": Ultralytics then resolves the folders next to this file, so the dataset can move\n'
        'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: cup\n')
    with open(args.out / 'video_splits.csv', 'w', newline='') as f:
        csv.writer(f).writerows([('video_id', 'split'), *sorted(videos.items())])
    for split in ('train', 'val', 'test'):
        n_vid = sum(s == split for s in videos.values())
        print(f'{split:5s}: {counts[split]} images, {boxes[split]} boxes, {n_vid} videos')
    print(f'unverified frames skipped: {counts["unverified"]}')
    if not counts['val'] or not counts['test']:
        print('WARNING: val or test is empty. Add more videos or pin some with --test-videos.')


if __name__ == '__main__':
    main()
