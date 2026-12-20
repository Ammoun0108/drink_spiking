"""Step 1: turn videos into a deduplicated set of sharp frames.

Samples each video at --fps, drops blurry frames (variance of the Laplacian)
and near-duplicates (difference hash compared against recently kept frames),
and writes one JPEG per kept frame plus frames.csv describing every frame.

The video id (file stem) is kept on every row so later steps can split
train/val/test by source video instead of by frame.

    python 01_extract_frames.py --videos raw_videos/ --out work/frames --fps 1
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.mpg', '.m4v'}


def video_id(path):
    return re.sub(r'[^A-Za-z0-9_-]+', '_', path.stem)[:60]


def dhash(gray, size=8):
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1])


def hamming(a, b):
    return int(np.unpackbits(a ^ b).sum())


def extract(path, out_dir, fps, min_sharpness, max_hash_dist, memory, max_side):
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(src_fps) or src_fps <= 0:
        src_fps = 25.0
    step = max(1, round(src_fps / fps))
    vid = video_id(path)
    (out_dir / vid).mkdir(parents=True, exist_ok=True)
    recent, rows, index = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if index % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            if max(h, w) > max_side:
                scale = max_side / max(h, w)
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            code = dhash(gray)
            nearest = min((hamming(code, c) for c in recent), default=64)
            t = index / src_fps
            status = 'kept'
            if sharpness < min_sharpness:
                status = 'blurry'
            elif nearest <= max_hash_dist:
                status = 'duplicate'
            name = f'{vid}_{t:08.2f}s.jpg'
            if status == 'kept':
                cv2.imwrite(str(out_dir / vid / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                recent = (recent + [code])[-memory:]
            rows.append({'video_id': vid, 'source_file': path.name, 'frame_index': index,
                         'time_s': round(t, 3), 'image': f'{vid}/{name}' if status == 'kept' else '',
                         'sharpness': round(sharpness, 1), 'hash_dist': nearest, 'status': status})
        index += 1
    cap.release()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--videos', required=True, type=Path, help='folder of videos (searched recursively)')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--fps', type=float, default=1.0, help='frames sampled per second of video')
    p.add_argument('--min-sharpness', type=float, default=30.0, help='Laplacian variance below this = blurry')
    p.add_argument('--max-hash-dist', type=int, default=6, help='dHash distance (0-64) at or below this = duplicate')
    p.add_argument('--memory', type=int, default=30, help='compare against this many recently kept frames')
    p.add_argument('--max-side', type=int, default=1920, help='downscale frames whose long side exceeds this')
    args = p.parse_args()

    videos = sorted(v for v in args.videos.rglob('*') if v.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f'No videos found in {args.videos}')
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for v in videos:
        rows = extract(v, args.out, args.fps, args.min_sharpness, args.max_hash_dist, args.memory, args.max_side)
        kept = sum(r['status'] == 'kept' for r in rows)
        print(f'{v.name}: sampled {len(rows)}, kept {kept}')
        all_rows += rows
    with open(args.out / 'frames.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f'Total kept: {sum(r["status"] == "kept" for r in all_rows)} -> {args.out / "frames.csv"}')


if __name__ == '__main__':
    main()
