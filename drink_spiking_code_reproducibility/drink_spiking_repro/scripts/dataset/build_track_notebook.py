"""Builds track_cups_hands.ipynb (Drink Guardian: cup tracking, hands, ownership, hand-cup distance, alerts)."""
import json, sys
cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md(r"""
# Drink Guardian: track cups and hands, flag potential spiking

For each frame of a video this notebook:
1. **tracks every cup** with your trained detector (`best.pt`) and gives it a stable ID (ByteTrack),
2. **tracks every person** with YOLO11-pose and turns each wrist into a **hand region** (a circle in front of the wrist, sized from the forearm),
3. keeps a **stable number** for every cup and person: if the tracker loses them (occlusion, moving, leaving the frame) and
   they come back, they are matched to their old number by appearance (and, for cups, position), so ownership is kept,
4. **assigns one owner per cup and one cup per owner**: the person whose hand was most often the closest one during the cup's first seconds,
   paired one-to-one so nobody owns two drinks,
5. computes the **hand-cup distance**: the shortest *image* distance (pixels) between the hand circle and the cup box (0 = touching),
6. raises a **potential-spiking alert** only if all three hold: the hand belongs to a **non-owner**, it is **within reach** of the cup, and it **stays there** at least `MIN_EVENT_SECONDS`
   (by default also only while the owner's own hand is off the cup, so clinking glasses or handing a drink back isn't flagged).

**How to run**: Runtime > Change runtime type > **T4 GPU**, drag `best.pt` and your video(s) into the **Files** panel (left), then Runtime > **Run all**.
Results (annotated video, per-frame CSV, alert list) are zipped to `/content/tracking_results.zip`, copied to Drive if `SAVE_TO_DRIVE`, and downloaded at the end.

**About distance**: with one ordinary camera at an unknown position there is no real-world (cm) distance. The notebook measures
distance in the image and only uses it to decide "within reach or not". Real distances need camera calibration, a depth camera, or an
approximate monocular depth model.
""")

md("## 1. Settings")
code(r'''
CUP_WEIGHTS  = "best.pt"        # your trained detector (drag into the Files panel). Also searched for in Drive results.
VIDEOS       = []               # empty = every video in /content (any folder) and MyDrive/drink_guardian/videos; or list paths
POSE_WEIGHTS = "yolo11s-pose.pt"  # downloaded automatically; "yolo11m-pose.pt" is more accurate, slower

CUP_CONF     = 0.5              # below ~0.5 the detector picks up red candle holders
CUP_IMGSZ    = 960              # same size you trained with
POSE_CONF    = 0.4
KPT_CONF     = 0.3              # ignore wrists/elbows the pose model isn't sure about

# hand region: circle centred HAND_OFFSET forearm-lengths beyond the wrist, radius HAND_RADIUS forearm-lengths
HAND_OFFSET  = 0.35
HAND_RADIUS  = 0.25
FOREARM_HISTORY_LEN = 100       # forearm lengths remembered per person (~2 s of both arms at 25 fps) to keep the circle steady

# "within reach": IMAGE distance between hand circle and cup box (pixels; not centimetres - see notes at the end).
# "cup_heights": limit = NEAR_CUP_HEIGHTS x the cup's box height, so it works at any resolution / zoom.
# "pixels":      limit = NEAR_PX pixels (simplest; must be re-tuned for each camera and resolution).
DISTANCE_UNIT     = "cup_heights"
NEAR_CUP_HEIGHTS  = 0.25
NEAR_PX           = 30
REQUIRE_OWNER_AWAY = True       # alert only while the owner's own hands are NOT on the cup (ignores clinking / passing)

# ownership
OWNERSHIP_SECONDS = 3.0         # owner = person whose hand is most often the closest during the cup's first N seconds
ONE_CUP_PER_OWNER = True        # each person owns at most one cup: the one they interacted with most
RETIRE_CUP_SECONDS = 120        # a cup NOT VISIBLE for this long is retired (finished / taken away) and its owner may claim a new one.
                                # A cup left on the table while its owner walks away stays visible, so it never retires.

# identity: keep the same cup / person number through occlusions, ID switches and leaving the frame
CUP_TRACK_SECONDS    = 3        # tracker memory for a hidden cup
CUP_REMEMBER_SECONDS = 600      # after that, a reappearing cup is re-matched to its old number ...
CUP_REMATCH_DIST     = 4.0      # ... if it is within this many cup heights of where it was last seen
CUP_REMATCH_SIM      = 0.5      # ... and looks similar (colour histogram, 0-1)
PERSON_TRACK_SECONDS = 10       # tracker memory for a person who is hidden or steps out
PERSON_REID          = True     # BoT-SORT appearance re-identification for people
PERSON_REMEMBER_SECONDS = 1800  # a person who comes back within this time gets their old number ...
PERSON_REMATCH_SIM   = 0.8      # ... if head+torso colours match this well (raise if different people get merged)
ALERT_GRACE_SECONDS = 1.0       # no alerts on a cup in the first second after its owner is (re)assigned
MIN_EVENT_SECONDS = 0.5         # a non-owner hand must stay within reach this long to raise an alert
EVENT_GAP_SECONDS = 0.3         # brief drop-outs shorter than this don't split an event

PROCESS_EVERY = 1               # 2 = every other frame (twice as fast; timings stay in seconds)
OUT_MAX_SIDE  = 1280            # annotated video is resized so its longest side is this
SAVE_TO_DRIVE = True
DRIVE_OUT     = "/content/drive/MyDrive/drink_guardian_results/tracking"
''')

md("## 2. Install, find weights and videos")
code(r'''
!nvidia-smi -L || echo "No GPU: Runtime > Change runtime type > T4 GPU"
!pip -q install "ultralytics==8.3.203" lap

import os, sys, glob, shutil, math, csv, json, zipfile
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np, cv2
IN_COLAB = "google.colab" in sys.modules
if SAVE_TO_DRIVE and IN_COLAB and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

def find_weights(name):
    for c in [name, f"/content/{name}", *glob.glob("/content/**/weights/best.pt", recursive=True),
              *glob.glob("/content/drive/MyDrive/drink_guardian_results/*/weights/best.pt")]:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"Put your {name} in the Files panel (or set CUP_WEIGHTS to its path).")
CUP_WEIGHTS = find_weights(CUP_WEIGHTS)

VID_EXT = (".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV")
if not VIDEOS:   # every video anywhere under /content (not our own outputs), plus Drive's drink_guardian/videos folder
    skip = ("/content/tracking_out", "/content/sample_data", "/content/drive")
    VIDEOS = sorted(p for p in glob.glob("/content/**/*", recursive=True) + glob.glob("/content/drive/MyDrive/drink_guardian/videos/*")
                    if p.endswith(VID_EXT) and not p.endswith(("_tracked.mp4", "_preview.mp4", "_raw.mp4"))
                    and (not p.startswith(skip) or "/drink_guardian/videos/" in p))
assert VIDEOS, "Drag a video into the Files panel (or list paths in VIDEOS), then re-run this cell."
OUT = Path("/content/tracking_out"); OUT.mkdir(exist_ok=True)
print("cup weights:", CUP_WEIGHTS)
print("videos:", *VIDEOS, sep="\n  ")
''')

md("## 3. Identity, geometry and ownership logic\nKept separate from the video loop so you can read and change the rules in one place.")
code(r'''
from scipy.optimize import linear_sum_assignment
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 7, 8, 9, 10      # COCO keypoint indices

FOREARM_HISTORY = defaultdict(list)                   # person -> recent forearm lengths (pixels)

def hand_regions(kpts, conf, person=None):
    """kpts (17,2), conf (17,) -> list of (side, cx, cy, r) hand circles.
    Size comes from THIS person's forearm length in the image, so people further from the camera get smaller circles.
    The length used is the person's median over the last ~2 s (both arms), so an arm pointing at the camera
    (which looks short) doesn't make the circle shrink for that frame."""
    hands, raw = [], []
    for side, e, w in (("L", L_ELBOW, L_WRIST), ("R", R_ELBOW, R_WRIST)):
        if conf[w] < KPT_CONF or conf[e] < KPT_CONF:
            continue
        fx, fy = kpts[w] - kpts[e]                     # forearm vector
        length = math.hypot(fx, fy)
        if length < 4:
            continue
        raw.append((side, kpts[w], fx / length, fy / length, length))
    if person is not None and raw:
        hist = FOREARM_HISTORY[person]
        hist.extend(l for *_, l in raw); del hist[:-FOREARM_HISTORY_LEN]
        scale = float(np.median(hist))
    for side, wr, ux, uy, length in raw:
        L = scale if person is not None else length
        cx, cy = wr[0] + HAND_OFFSET * L * ux, wr[1] + HAND_OFFSET * L * uy
        hands.append((side, float(cx), float(cy), HAND_RADIUS * L))
    return hands

def circle_box_distance(cx, cy, r, box):
    """Shortest IMAGE distance (pixels) between a circle and a box (x1,y1,x2,y2); 0 if they touch/overlap.
    This is not a real-world distance: one uncalibrated camera can't give centimetres."""
    x1, y1, x2, y2 = box
    dx = max(x1 - cx, 0, cx - x2)
    dy = max(y1 - cy, 0, cy - y2)
    return max(0.0, math.hypot(dx, dy) - r)

def near_limit(box):
    """'Within reach' threshold in pixels for this cup."""
    return NEAR_PX if DISTANCE_UNIT == "pixels" else NEAR_CUP_HEIGHTS * max(1.0, box[3] - box[1])

def appearance(frame, box, upper=False):
    """Colour fingerprint (HSV histogram) of a box; for people only the upper 60% (head + torso)."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    if upper:
        y2 = y1 + int(0.6 * (y2 - y1))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return np.zeros(128, np.float32)
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    return h / (np.linalg.norm(h) + 1e-6)

class Registry:
    """Gives cups / people a STABLE number that survives tracker ID changes.
    The tracker (ByteTrack / BoT-SORT) gives a new ID when it loses something for too long; when such a new ID
    appears, it is matched to a recently lost entity by appearance (and, for cups, by being near where it was last seen)."""
    def __init__(self, fps, remember_s, min_sim, upper, max_jump=None):
        self.remember, self.min_sim, self.upper, self.max_jump = remember_s * fps, min_sim, upper, max_jump
        self.map, self.ents, self.next = {}, {}, 1
    def resolve(self, f, frame, dets):
        """dets: [(tracker_id, box)] -> {stable_id: box}"""
        out = {}
        taken = {self.map[t] for t, _ in dets if t in self.map}
        for tid, box in dets:
            h = appearance(frame, box, self.upper)
            if tid not in self.map:
                best, best_s = None, self.min_sim
                for sid, e in self.ents.items():
                    if sid in taken or e["last"] >= f or f - e["last"] > self.remember:
                        continue
                    s = float(np.dot(h, e["hist"]))
                    if self.max_jump is not None:
                        eh = max(1.0, e["box"][3] - e["box"][1])
                        d = math.hypot((box[0] + box[2] - e["box"][0] - e["box"][2]) / 2,
                                       (box[1] + box[3] - e["box"][1] - e["box"][3]) / 2) / eh
                        if d > self.max_jump:
                            continue
                        s += 0.1 * (1 - d / self.max_jump)          # prefer the nearer of two look-alikes
                    if s > best_s:
                        best, best_s = sid, s
                if best is None:
                    best = self.next; self.next += 1
                self.map[tid] = best; taken.add(best)
            sid = self.map[tid]
            e = self.ents.setdefault(sid, {"hist": h, "first": f})
            e["hist"] = 0.9 * e["hist"] + 0.1 * h
            e["hist"] /= np.linalg.norm(e["hist"]) + 1e-6
            e["box"], e["last"] = box, f
            out[sid] = box
        return out
    def lost_for(self, sid, f):
        return f - self.ents[sid]["last"]

class Ownership:
    """Owner of a cup = the person whose hand was most often the CLOSEST hand to it during its first OWNERSHIP_SECONDS.
    With ONE_CUP_PER_OWNER, cups and people are paired one-to-one (Hungarian assignment on those counts), so a person
    who touched two cups owns only the one they interacted with most; the other goes to its next-best person.
    A cup unseen for RETIRE_CUP_SECONDS is retired, which frees its owner to claim a new drink."""
    def __init__(self, fps):
        self.window, self.retire_after = OWNERSHIP_SECONDS * fps, RETIRE_CUP_SECONDS * fps
        self.first_seen, self.votes, self.decided, self.owner, self.retired = {}, defaultdict(Counter), set(), {}, set()
        self.assigned_at = {}
        self.log = []
    def update(self, f, cup, closest_person):
        if cup in self.retired:
            return None
        self.first_seen.setdefault(cup, f)
        if cup not in self.decided:
            if closest_person is not None:
                self.votes[cup][closest_person] += 1
            if f - self.first_seen[cup] >= self.window and self.votes[cup]:
                self.decided.add(cup); self._solve(f)
        elif cup not in self.owner and closest_person is not None and closest_person not in self.owner.values():
            # still unclaimed after its first seconds (its early toucher already owns another cup):
            # keep counting hands of people who don't own a cup yet, and re-assign once a second
            self.votes[cup][closest_person] += 1
            if (f - self.first_seen[cup]) % max(1, int(self.window / OWNERSHIP_SECONDS)) == 0:
                self._solve(f)
        return self.owner.get(cup)
    def retire_lost(self, f, cups_registry):
        for cup in list(self.decided):
            if cups_registry.lost_for(cup, f) > self.retire_after:
                self.decided.discard(cup); self.retired.add(cup)
                self.log.append({"frame": f, "event": "retired", "cup": cup, "owner": self.owner.pop(cup, None)})
                self._solve(f)
    def _solve(self, f):
        cups = sorted(self.decided)
        people = sorted({p for c in cups for p in self.votes[c]})
        new = {}
        if ONE_CUP_PER_OWNER and cups and people:
            m = np.array([[self.votes[c][p] for p in people] for c in cups], float)
            rows, cols = linear_sum_assignment(-m)
            new = {cups[r]: people[c] for r, c in zip(rows, cols) if m[r, c] > 0}
        else:
            new = {c: self.votes[c].most_common(1)[0][0] for c in cups}
        for c in cups:
            if new.get(c) != self.owner.get(c):
                self.assigned_at[c] = f
                self.log.append({"frame": f, "event": "owner", "cup": c, "owner": new.get(c), "was": self.owner.get(c)})
        self.owner = new

class Events:
    """Turns per-frame 'non-owner within reach' flags into alert events with a minimum duration."""
    def __init__(self, fps):
        self.fps, self.open, self.done = fps, {}, []
        self.min_len, self.gap = MIN_EVENT_SECONDS * fps, EVENT_GAP_SECONDS * fps
    def update(self, f, active_pairs, min_dist):
        for key in active_pairs:                          # key = (cup_id, person_id)
            e = self.open.setdefault(key, {"start": f, "last": f, "min_dist_px": 1e9})
            e["last"] = f; e["min_dist_px"] = min(e["min_dist_px"], min_dist[key])
        for key in [k for k, e in self.open.items() if f - e["last"] > self.gap]:
            self._close(key)
    def alerting(self, f):
        return {k for k, e in self.open.items() if e["last"] == f and e["last"] - e["start"] + 1 >= self.min_len}
    def _close(self, key):
        e = self.open.pop(key)
        if e["last"] - e["start"] + 1 >= self.min_len:
            self.done.append({"cup_id": key[0], "person_id": key[1], **e})
    def finish(self):
        for key in list(self.open):
            self._close(key)
        return self.done
''')

md("## 4. Run on each video\nPrints progress; on a T4 expect roughly 6-12 frames per second at 4K input. Cup and person numbers in the output are the STABLE ids, not the raw tracker ids.")
code(r'''
from ultralytics import YOLO
import yaml
PALETTE = [(255, 99, 71), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
           (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128)]
col = lambda i: PALETTE[int(i) % len(PALETTE)] if i is not None else (200, 200, 200)

def tracker_cfg(kind, fps):
    """Cups: ByteTrack. People: BoT-SORT with appearance re-identification. Both remember lost tracks longer than default;
    no camera-motion compensation because the camera is fixed."""
    import ultralytics
    base = Path(ultralytics.__file__).parent / "cfg/trackers" / ("bytetrack.yaml" if kind == "cup" else "botsort.yaml")
    cfg = yaml.safe_load(open(base))
    if kind == "cup":
        cfg["track_buffer"] = int(fps * CUP_TRACK_SECONDS)
    else:
        cfg.update(track_buffer=int(fps * PERSON_TRACK_SECONDS), gmc_method="none", with_reid=PERSON_REID, model="auto")
    p = OUT / f"{kind}_tracker.yaml"; yaml.safe_dump(cfg, open(p, "w")); return str(p)

def process(video):
    cup_model, pose_model = YOLO(CUP_WEIGHTS), YOLO(POSE_WEIGHTS)     # fresh trackers per video
    FOREARM_HISTORY.clear()
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, OUT_MAX_SIDE / max(W, H))
    stem = Path(video).stem
    raw = OUT / f"{stem}_raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps / PROCESS_EVERY, (int(W * s), int(H * s)))
    cup_trk, person_trk = tracker_cfg("cup", fps), tracker_cfg("person", fps)
    cups_reg = Registry(fps, CUP_REMEMBER_SECONDS, CUP_REMATCH_SIM, upper=False, max_jump=CUP_REMATCH_DIST)
    people_reg = Registry(fps, PERSON_REMEMBER_SECONDS, PERSON_REMATCH_SIM, upper=True)
    own, ev = Ownership(fps), Events(fps)
    rows, f = [], -1
    while True:
        ok, frame = cap.read(); f += 1
        if not ok:
            break
        if f % PROCESS_EVERY:
            continue
        cups = cup_model.track(frame, persist=True, conf=CUP_CONF, imgsz=CUP_IMGSZ, tracker=cup_trk, verbose=False)[0]
        pose = pose_model.track(frame, persist=True, conf=POSE_CONF, tracker=person_trk, verbose=False)[0]

        pdets, hands_of = [], {}
        if pose.boxes.id is not None and pose.keypoints is not None:
            for tid, b, k, c in zip(pose.boxes.id.int().tolist(), pose.boxes.xyxy.cpu().numpy().tolist(),
                                    pose.keypoints.xy.cpu().numpy(), pose.keypoints.conf.cpu().numpy()):
                pdets.append((tid, b)); hands_of[tid] = (k, c)
        people = people_reg.resolve(f, frame, pdets)                      # stable person id -> box
        hands = {people_reg.map[t]: hand_regions(k, c, people_reg.map[t]) for t, (k, c) in hands_of.items()}
        cdets, confs = [], {}
        if cups.boxes.id is not None:
            for tid, b, c in zip(cups.boxes.id.int().tolist(), cups.boxes.xyxy.cpu().numpy().tolist(), cups.boxes.conf.tolist()):
                cdets.append((tid, b)); confs[tid] = c
        cup_now = cups_reg.resolve(f, frame, cdets)                       # stable cup id -> box

        # each hand interacts with at most ONE cup: the nearest one (glasses standing together overlap in 2D,
        # so without this a hand holding one glass would also "touch" its neighbour)
        dist = {}                                                         # (cup, person, side) -> px
        nearest_cup = {}                                                  # (person, side) -> cup
        for pid, hs in hands.items():
            for side, hx, hy, r in hs:
                for cid, box in cup_now.items():
                    d = circle_box_distance(hx, hy, r, box)
                    dist[(cid, pid, side)] = d
                    rows.append({"frame": f, "time_s": round(f / fps, 3), "cup_id": cid, "person_id": pid, "hand": side,
                                 "dist_px": round(d, 1), "near_limit_px": round(near_limit(box), 1)})
                    if (pid, side) not in nearest_cup or d < dist[(nearest_cup[(pid, side)], pid, side)]:
                        nearest_cup[(pid, side)] = cid
        active, min_dist, near_info = set(), {}, []
        for cid, box in cup_now.items():
            lim = near_limit(box)
            best = {}                                                     # person -> closest hand distance (px)
            for pid, hs in hands.items():
                for side, hx, hy, r in hs:
                    d = dist[(cid, pid, side)]
                    if d <= lim and nearest_cup[(pid, side)] == cid:
                        best[pid] = min(best.get(pid, 1e9), d)
                        near_info.append((cid, pid, hx, hy, box))
            closest = min(best, key=best.get) if best else None
            owner = own.update(f, cid, closest)
            owner_on_cup = owner in best
            for pid in best:
                settled = f - own.assigned_at.get(cid, f) >= ALERT_GRACE_SECONDS * fps
                if owner is not None and settled and pid != owner and not (REQUIRE_OWNER_AWAY and owner_on_cup):
                    active.add((cid, pid)); min_dist[(cid, pid)] = best[pid]
        own.retire_lost(f, cups_reg)
        ev.update(f, active, min_dist)
        alerts = ev.alerting(f)

        # ---- draw ----
        img = frame
        t = max(2, int(3 / s))
        for pid, hs in hands.items():
            for side, hx, hy, r in hs:
                cv2.circle(img, (int(hx), int(hy)), int(r), col(pid), t)
                cv2.putText(img, f"P{pid}{side}", (int(hx - r), int(hy - r) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6 / s, col(pid), t)
        for pid, b in people.items():
            cv2.putText(img, f"P{pid}", (int(b[0]), int(b[1]) + int(30 / s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 / s, col(pid), t + 1)
        for cid, pid, hx, hy, box in near_info:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            cv2.line(img, (int(hx), int(hy)), (int(cx), int(cy)), col(pid), t)
        alert_cups = {c for c, _ in alerts}
        for cid, box in cup_now.items():
            owner = own.owner.get(cid)
            red = cid in alert_cups
            c = (0, 0, 255) if red else col(owner)
            cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), c, t * (2 if red else 1))
            label = f"cup{cid} owner P{owner}" if owner is not None else f"cup{cid} owner ?"
            cv2.putText(img, label, (int(box[0]), int(box[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6 / s, c, t)
        if alerts:
            msg = "POTENTIAL SPIKING: " + ", ".join(f"P{p} at cup{c}" for c, p in sorted(alerts))
            cv2.putText(img, msg, (20, int(60 / s)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 / s, (0, 0, 255), t + 1)
        cv2.putText(img, f"{f / fps:6.2f}s", (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8 / s, (255, 255, 255), t)
        writer.write(cv2.resize(img, (int(W * s), int(H * s))))
        if f % (PROCESS_EVERY * 100) == 0:
            print(f"  {stem}: frame {f}/{n}  cups={len(cup_now)} people={len(people)} alerts={len(alerts)}")
    cap.release(); writer.release()

    events = ev.finish()
    for e in events:
        e.update(start_s=round(e["start"] / fps, 2), end_s=round(e["last"] / fps, 2),
                 duration_s=round((e["last"] - e["start"] + 1) / fps, 2),
                 owner_id=own.owner.get(e["cup_id"]), min_dist_px=round(e.pop("min_dist_px"), 1))
    final = OUT / f"{stem}_tracked.mp4"                                    # browser-playable H.264 copy
    os.system(f'ffmpeg -y -loglevel error -i "{raw}" -c:v libx264 -pix_fmt yuv420p -crf 23 "{final}" && rm "{raw}"')
    if not final.exists():
        shutil.move(raw, final)
    with open(OUT / f"{stem}_distances.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "time_s", "cup_id", "person_id", "hand", "dist_px", "near_limit_px"])
        w.writeheader(); w.writerows(rows)
    with open(OUT / f"{stem}_alerts.csv", "w", newline="") as fh:
        fields = ["cup_id", "owner_id", "person_id", "start_s", "end_s", "duration_s", "min_dist_px", "start", "last"]
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(events)
    summary = {"owners": {f"cup{c}": f"P{p}" for c, p in sorted(own.owner.items())},
               "ownership_log": [{**e, "time_s": round(e["frame"] / fps, 2)} for e in own.log],
               "cups_seen": len(cups_reg.ents), "people_seen": len(people_reg.ents),
               "cup_tracker_ids_merged": len(cups_reg.map) - len(cups_reg.ents),
               "person_tracker_ids_merged": len(people_reg.map) - len(people_reg.ents)}
    json.dump(summary, open(OUT / f"{stem}_owners.json", "w"), indent=1)
    print(f"{stem}: {summary['cups_seen']} cups, {summary['people_seen']} people "
          f"(re-joined {summary['cup_tracker_ids_merged']} cup and {summary['person_tracker_ids_merged']} person tracker IDs); "
          f"owners {summary['owners']}; {len(events)} alert(s)")
    for e in events:
        print(f"   ALERT cup{e['cup_id']} (owner P{e['owner_id']}) touched by P{e['person_id']} "
              f"{e['start_s']}-{e['end_s']} s, closest {e['min_dist_px']} px")
    return final

try:
    finals = [process(v) for v in VIDEOS]
except Exception as e:
    if not PERSON_REID:
        raise
    print("Re-identification model failed (", e, ") -> running without it")
    PERSON_REID = False
    finals = [process(v) for v in VIDEOS]
''')

md("## 5. Save and download the results")
code(r'''
for p in OUT.iterdir():                     # drop results of videos that are no longer in VIDEOS
    if p.suffix != ".yaml" and not any(p.name.startswith(Path(v).stem + "_") for v in VIDEOS):
        p.unlink()
z = "/content/tracking_results.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in OUT.iterdir():
        zf.write(p, p.name)
print("saved", z, f"({os.path.getsize(z)/1e6:.1f} MB)")
if SAVE_TO_DRIVE and os.path.isdir("/content/drive/MyDrive"):
    os.makedirs(DRIVE_OUT, exist_ok=True); shutil.copy(z, DRIVE_OUT); print("copied to", DRIVE_OUT)
if IN_COLAB:
    try:
        from google.colab import files; files.download(z)
    except Exception as e:
        print("Download didn't start; right-click the zip in the Files panel > Download.", e)
''')

md("## 6. Watch the results here\nShows every tracked video in the notebook (a small preview copy is made so big videos still play), with its alerts listed underneath.")
code(r'''
import subprocess, pandas as pd
from IPython.display import Video, HTML, display
for v in [OUT / f"{Path(x).stem}_tracked.mp4" for x in VIDEOS if (OUT / f"{Path(x).stem}_tracked.mp4").exists()]:   # only this run's videos
    stem = v.name[:-len("_tracked.mp4")]
    prev = OUT / f"{stem}_preview.mp4"
    if not prev.exists():   # 720 px wide, lower quality: plays inline even for long 4K videos
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(v), "-vf", "scale='min(720,iw)':-2",
                        "-c:v", "libx264", "-crf", "30", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(prev)])
    print("\n=====", stem, "=====")
    if prev.stat().st_size < 80e6:
        display(Video(str(prev), embed=True, width=640))
    else:
        print("Too big to show here, download it from the Files panel:", v)
    alerts = OUT / f"{stem}_alerts.csv"
    df = pd.read_csv(alerts) if alerts.exists() else pd.DataFrame()
    display(df[["cup_id", "owner_id", "person_id", "start_s", "end_s", "duration_s"]] if len(df) else HTML("<i>no alerts</i>"))
''')

md(r"""
## Reading the output
- `*_tracked.mp4`: cups boxed in their owner's colour with `cupN owner Pk`; hand circles labelled `PkL` / `PkR`; a line joins a hand to a cup it can reach; the cup turns **red** and a banner appears during an alert.
- `*_alerts.csv`: one row per alert: cup, owner, the other person, start/end time, closest distance (in cup heights).
- `*_distances.csv`: every hand-cup distance in every frame, for your own plots or thresholds.
- `*_owners.json`: final owners, every ownership change/retirement with its time, and how many lost tracker IDs were re-joined.

## Known limits (worth saying on the poster)
- **Re-identification is by colour**, so two people in very similar clothes, or identical glasses swapped while both are hidden, can be mixed up.
  A trained person re-ID network would be the next step.
- **2D only**: a hand passing in front of a cup (closer to the camera) can look like it touches it. A depth estimate would filter those.
- **Hands are estimated from wrists** (pose keypoints), not segmented; a hand-segmentation model can replace `hand_regions()` without touching the rest.
- A non-owner hand near a cup is **not proof of spiking** (a bartender, a friend passing a drink). Alerts mark moments for a human to review.
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "cells": []}
for i, (t, s) in enumerate(cells):
    c = {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True), "id": f"t{i:02d}"}
    if t == "code":
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1], len(cells), "cells")
