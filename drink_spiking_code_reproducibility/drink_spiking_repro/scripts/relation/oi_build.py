"""Relation pairs from Open Images photos (CC BY 2.0 images, CC BY 4.0 annotations) with person-holds/drinks-cup relationships.
Uses the exact notebook code (settings, relcore, hand regions) so features match. Output: relation_data_openimages/ (same format
as COLLECT_PAIRS in the run notebook). Usage: python oi_build.py <notebook> <oi_dir> <out_dir> <n_holds>"""
import json, sys, os, glob, csv, random, urllib.request, collections, math
import numpy as np, cv2
nb_path, oi_dir, out_dir, n_holds = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cells = [''.join(c['source']) for c in json.load(open(nb_path))['cells'] if c['cell_type'] == 'code']
g = {"__name__": "__main__", "os": os, "glob": glob, "sys": sys}
exec(cells[0] + "\nSAVE_TO_DRIVE=False\n", g)                   # settings
exec("from pathlib import Path\nimport math, csv, json\nfrom collections import defaultdict, Counter\nimport numpy as np, cv2\n", g)
exec(cells[2].replace('head_path = next(', 'head_path = None and next('), g)   # relcore + SAM (no head)
exec(cells[3], g)                                                 # hand_regions etc.
from ultralytics import YOLO
pose, cupdet = YOLO("yolo11s-pose.pt"), YOLO("/content/best.pt")

names = {r[0]: r[1] for r in csv.reader(open(f"{oi_dir}/class-descriptions-boxable.csv"))}
PEOPLE = {"Man", "Woman", "Boy", "Girl", "Person"}
CUPS = {"Mug", "Coffee cup", "Wine glass", "Beer", "Cocktail", "Juice", "Wine", "Coffee", "Tea"}
rels = collections.defaultdict(list)
for fn, split in [("oidv6-train-annotations-vrd.csv", "train"), ("validation-annotations-vrd.csv", "validation"), ("test-annotations-vrd.csv", "test")]:
    for r in csv.DictReader(open(f"{oi_dir}/{fn}")):
        a, b, rel = names.get(r["LabelName1"]), names.get(r["LabelName2"]), r["RelationshipLabel"]
        if a in PEOPLE and b in CUPS and rel in ("holds", "drink"):
            rels[(split, r["ImageID"])].append((rel, [float(r[k]) for k in ("XMin1", "YMin1", "XMax1", "YMax1")],
                                                 [float(r[k]) for k in ("XMin2", "YMin2", "XMax2", "YMax2")], b))
random.seed(0)
drink = [k for k, v in rels.items() if any(x[0] == "drink" for x in v)]
holds = [k for k, v in rels.items() if k not in set(drink)]
keys = drink + random.sample(holds, min(n_holds, len(holds)))
print(len(drink), "drink images +", len(keys) - len(drink), "holds images")

def iou(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0

os.makedirs(f"{out_dir}/images", exist_ok=True)
feats, kinds, pairs, n_samples, attrib = [], [], [], 0, []
for n, (split, iid) in enumerate(keys):
    p = f"{oi_dir}/img/{iid}.jpg"
    if not os.path.exists(p):
        os.makedirs(f"{oi_dir}/img", exist_ok=True)
        try:
            urllib.request.urlretrieve(f"https://open-images-dataset.s3.amazonaws.com/{split}/{iid}.jpg", p)
        except Exception as e:
            print("skip", iid, e); continue
    img = cv2.imread(p)
    if img is None:
        continue
    s = min(1.0, 1280 / max(img.shape[:2]))                       # same order of resolution as video frames
    img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    H, W = img.shape[:2]
    P = pose(img, conf=g["POSE_CONF"], verbose=False)[0]
    people, hands, kpts_of = {}, {}, {}
    if P.keypoints is not None:
        for i, (b, k, c) in enumerate(zip(P.boxes.xyxy.cpu().numpy().tolist(), P.keypoints.xy.cpu().numpy(), P.keypoints.conf.cpu().numpy())):
            people[i + 1] = b; kpts_of[i + 1] = (k, c); hands[i + 1] = g["hand_regions"](k, c, None)
    cup_now, oi_of = {}, {}
    for rel, pb, cb, cname in rels[(split, iid)]:
        box = [cb[0] * W, cb[1] * H, cb[2] * W, cb[3] * H]
        cid = next((c for c, b in cup_now.items() if iou(b, box) > 0.7), None)
        if cid is None:
            cid = len(cup_now) + 1; cup_now[cid] = box
        pbox = [pb[0] * W, pb[1] * H, pb[2] * W, pb[3] * H]
        pid = max(people, key=lambda q: iou(people[q], pbox), default=None)
        if pid is not None and iou(people[pid], pbox) > 0.4:
            oi_of[(cid, pid)] = rel
    for b in cupdet(img, conf=g["CUP_CONF"], imgsz=g["CUP_IMGSZ"], verbose=False)[0].boxes.xyxy.cpu().numpy().tolist():
        if all(iou(b, c) < 0.5 for c in cup_now.values()):
            cup_now[len(cup_now) + 1] = b
    A = g["analyse"](img, cup_now, people, hands, kpts_of, g["SEG"], None, 0)
    if A is None:
        continue
    for pr in A["pairs"]:
        oi = oi_of.get((pr["cid"], pr["pid"]), "")
        name = f"oi_{iid}_P{pr['pid']}{pr['side']}_cup{pr['cid']}.jpg"
        cv2.imwrite(f"{out_dir}/images/{name}", g["draw_pair"](img, A, pr, f"OI {iid[:8]} P{pr['pid']}{pr['side']} cup{pr['cid']}  rule: {pr['rule']}  OI: {oi or '-'}"))
        pairs.append({"source": "openimages", "sample": n_samples, "frame": iid, "time_s": "", "person_id": pr["pid"], "hand": pr["side"],
                      "cup_id": pr["cid"], "owner_id": "", "is_owner": "", "hand_obj": len(kinds) + pr["hand_i"], "cup_obj": len(kinds) + pr["cup_i"],
                      **{f"geo_{k}": float(v) for k, v in zip(g["GEO_NAMES"], pr["geo"])},
                      "rule": pr["rule"], "label": pr["rule"], "reviewed": "", "image": name, "oi_relation": oi})
    feats.append(A["feats"].astype(np.float16)); kinds += [(n_samples, int(k)) for k in A["kinds"]]
    n_samples += 1; attrib.append(f"https://storage.googleapis.com/openimages/web/visualizer/index.html?set={split}&type=relationships&c=&id={iid}")
    if n % 25 == 0:
        print(n, "/", len(keys), "images,", len(pairs), "pairs", flush=True)
np.savez_compressed(f"{out_dir}/features.npz", feats=np.concatenate(feats), obj_sample=np.array([a for a, _ in kinds]), obj_kind=np.array([b for _, b in kinds]))
with open(f"{out_dir}/pairs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
open(f"{out_dir}/open_images_sources.txt", "w").write("Images: Open Images (CC BY 2.0, see each image's page), annotations CC BY 4.0\n" + "\n".join(attrib))
print("done", n_samples, "images with pairs,", len(pairs), "pairs")
