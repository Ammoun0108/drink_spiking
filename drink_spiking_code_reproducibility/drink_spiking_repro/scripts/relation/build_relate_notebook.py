"""Builds relate_cups_hands.ipynb: tracking notebook + Relate-Anything-style relation stage (SAM masks/features + trained head).

Reuses the settings / install / identity+ownership cells of track_cups_hands.ipynb verbatim and embeds relcore.py
(the same code the training data was made with).
Usage: python build_relate_notebook.py <track_cups_hands.ipynb> <relcore.py> <out.ipynb>
"""
import json, sys

src_nb, core_py, out_nb = sys.argv[1:4]
old = [''.join(c["source"]) for c in json.load(open(src_nb))["cells"]]
OLD_SETTINGS, OLD_INSTALL, OLD_LOGIC = old[2], old[4], old[6]
CORE = open(core_py).read()
assert OLD_SETTINGS.startswith('CUP_WEIGHTS') and 'find_weights' in OLD_INSTALL and 'class Ownership' in OLD_LOGIC

cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))
def sub(text, a, b):
    assert text.count(a) == 1, a
    return text.replace(a, b)

md(r"""
# Drink Guardian: who is doing what to which drink (tracking + relation model)

This is the tracking notebook (`track_cups_hands.ipynb`) plus a **relation stage built on the logic of the Relate Anything Model**:
every object gets a **Segment Anything (SAM) mask and feature**, and every **hand -> cup pair** gets a relation:

| relation | meaning |
|---|---|
| `none` | hand near the cup but not acting on it |
| `touching` | hand in contact with the cup |
| `holding` | hand grasping / carrying the cup |
| `over` | hand above the cup's rim (reaching over / dropping something in) |
| `drinking` | cup at the person's mouth |
| `pushing` | hand on the cup while it slides along the table without being lifted (moving it closer, making room): harmless, never an alert |

The relation comes from **our own relation head** (`relation_head.pt`, trained with `train_relation_head.ipynb` on bar frames),
or, if you don't give it one, from the **hand-written rules** on the SAM masks (contact, rim, motion, mouth). The pretrained Relate
Anything model is **not** used; only SAM (off the shelf) for masks and features.

**Alerts (potential spiking)**: someone who is **not the cup's owner** is `over` the cup for `OVER_MIN_SECONDS`, or is
`touching / holding` it for `TOUCH_MIN_SECONDS` while the owner's hand is off it. The old distance-only rule runs alongside,
so you can compare `distance` vs `rules` vs `learned` on the same video.

**Incidents**: the distance alert is the trigger. When a non-owner's hand comes within reach of a cup, the frames from
`PRE_SECONDS` before to `POST_SECONDS` after are saved as a short clip, and everything the checks saw in that window is written as an
action summary, e.g. `12.4 s: P2 (not the owner) came within reach of cup1 | P2 (not the owner): hand over cup1 about 0.6 s
(12.4-13.0 s) | drink: CHANGED after the visit (score 0.41) | ALERT: rules/over by P2 + drink changed`.

**Drop-in checks (rule-based, no training)**: the dropped object is too small to see, so two checks look around it.
(1) *Drink change*: after every visit of a non-owner's hand, the inside of the cup is compared before vs after (colour, brightness,
fizz, liquid level). An alert followed by a change is a stronger alert. (2) *No-hand motion* (experimental): motion just above a cup's
opening while no hand is near (something thrown in). Both are written to their own CSV with a `(y/n)` column for you to fill in.

**How to run**: Runtime > Change runtime type > **T4 GPU**; drag `best.pt`, `relation_head.pt` and your video(s) into the **Files**
panel; (optional) fill `GROUND_TRUTH`; Runtime > **Run all**.
""")

md("## 1. Settings")
code(OLD_SETTINGS + r'''

# ---------------- Relation stage (Relate Anything logic) ----------------
USE_RELATIONS     = True
SAM_WEIGHTS       = "sam_b.pt"          # off-the-shelf Segment Anything (base), downloaded automatically. Keep it: the head was trained on its features
RELATION_HEAD     = "relation_head.pt"  # from train_relation_head.ipynb. If not found, the rule-based relations are used
REL_EVERY_SECONDS = 0.2                 # relations are computed at most 5x per second, and only when a hand is within 1 cup height of a cup
REL_HOLD_SECONDS  = 0.5                 # a relation stays valid this long between two computations
REL_MIN_PROB      = 0.5                 # learned head: an acting relation counts only if its probability is at least this
OVER_MIN_SECONDS  = 0.3                 # alert: non-owner hand OVER someone's cup at least this long
TOUCH_MIN_SECONDS = 1.0                 # alert: non-owner touching / holding someone's cup at least this long (while the owner's hand is away)
OWNER_VOTES       = 3                   # ownership votes added when someone is seen holding / drinking a cup in its first seconds
ALERT_MODE        = "rules"             # rule drawn on the video: "distance", "rules" or "learned" (all are saved to the CSV). "rules" until the head has seen tampering clips: on photos it learned holding/drinking but not "over"
SAVE_SNAPSHOTS    = True                # picture (masks + relation) for every alert

# ---------------- Incidents: the distance alert is the trigger ----------------
# When a non-owner's hand comes within reach of a cup, an incident opens. The frames from PRE_SECONDS before it to POST_SECONDS
# after the last moment the hand was near are kept as a clip, and everything the checks below saw in that window is turned into
# a plain-language action summary ("P2 (not the owner): hand over cup1 for 0.5 s ... the drink changed afterwards").
PRE_SECONDS   = 3.0
POST_SECONDS  = 3.0
SAVE_INCIDENT_CLIPS = True

# ---------------- Drop-in checks: rule-based, nothing to train ----------------
# The dropped object itself is too small to see. These checks look at what has to happen around a drop.
CHECK_DRINK_CHANGE   = True    # compare the inside of the cup BEFORE and AFTER a non-owner's hand visit (colour, brightness, fizz, level)
CHANGE_AFTER_SECONDS = 1.0     # hand-free time after the visit used for the "after" picture
CHANGE_THRESH        = 0.35    # change score (0-1) from which the drink counts as changed. Set on normal clips only: tune it on staged drops
CHECK_NOHAND_MOTION  = True    # EXPERIMENTAL: motion just above a cup's opening while no hand is near it (something thrown in)
MOTION_MIN_FRAC      = 0.25    # share of the zone above the opening, and of the rim, that must change between frames. A guess: tune it

# ---------------- Optional: collect training pairs from your own videos ----------------
COLLECT_PAIRS         = False           # True: also save every examined hand-cup pair (features + picture, pre-labelled by the rules)
COLLECT_EVERY_SECONDS = 0.1             # -> relation_data_<video>.zip, which train_relation_head.ipynb can use after you check the labels

# ---------------- Optional: ground truth for evaluation ----------------
# For each video (file name without extension): the (start_s, end_s) of every spiking act you STAGED. [] = nothing suspicious happens.
GROUND_TRUTH = {
    # "my_staged_clip": [(12.0, 15.5), (40.0, 43.0)],
}
GT_TOLERANCE_S = 1.0
''')

md("## 2. Install, find weights and videos")
code(OLD_INSTALL)

md(r"""
## 3. Relation core: SAM masks + features, pair measurements, rules, relation head
Exactly the code the training set was built with (`relcore.py`), so features at run time match the training features.
""")
code(CORE + r'''

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEG = HEAD = None
if USE_RELATIONS:
    SEG = Segmenter(SAM_WEIGHTS)
    head_path = next((p for p in [RELATION_HEAD, f"/content/{RELATION_HEAD}", *glob.glob("/content/**/relation_head*.pt", recursive=True)]
                      if os.path.isfile(p)), None)
    if head_path:
        HEAD, HEAD_INFO = load_head(head_path, DEVICE)
        print("relation head:", head_path, "| trained on", HEAD_INFO.get("trained_on"), "| held-out scores", HEAD_INFO.get("metrics"))
    else:
        print("No relation_head.pt found: using the rule-based relations only.")
METHODS = (["rules"] + (["learned"] if HEAD is not None else [])) if USE_RELATIONS else []
MODES = ["distance"] + METHODS
if ALERT_MODE not in MODES:
    ALERT_MODE = MODES[-1]
print("alert rules:", MODES, "| drawn on the video:", ALERT_MODE)
''')

md("## 4. Identity, geometry and ownership logic (unchanged from the tracking notebook)")
OWN_VOTES = r'''    def add_votes(self, cup, person, n):
        """Extra ownership evidence (holding / drinking) while the cup's owner is still being decided."""
        if cup not in self.decided and cup not in self.retired:
            self.votes[cup][person] += n
    def retire_lost(self, f, cups_registry):'''
code(sub(OLD_LOGIC, "    def retire_lost(self, f, cups_registry):", OWN_VOTES) + r'''

class RelEvents(Events):
    """Events with their own minimum duration, remembering which relation was seen."""
    def __init__(self, fps, min_seconds):
        super().__init__(fps)
        self.min_len = min_seconds * fps
    def update(self, f, active_pairs, min_dist, rel=None):
        super().update(f, active_pairs, min_dist)
        for key in active_pairs:
            if rel and key in rel and key in self.open:
                self.open[key].setdefault("relations", set()).add(rel[key])
''')

md(r"""
## 5. Run on each video
On a T4 the relation stage adds roughly 0.1-0.2 s each time it runs (SAM base on a small crop), only while a hand is near a cup.
""")
code(r'''
from ultralytics import YOLO
import yaml, time
PALETTE = [(255, 99, 71), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
           (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128)]
col = lambda i: PALETTE[int(i) % len(PALETTE)] if i is not None else (200, 200, 200)
PRIORITY = ["drinking", "holding", "over", "pushing", "touching", "none"]   # how several hands of one person are summarised
CONTACT = ("touching", "holding", "drinking", "pushing")
PUSH_MOVE, PUSH_LIFT = 0.25, 0.3       # pushing = cup slid >= 0.25 cup heights in the last 1.5 s without being lifted >= 0.3 cup heights

def is_pushed(hist):
    """Cup moved along the table (slid / pushed closer) rather than picked up. hist = [(frame, box), ...] of the last 1.5 s."""
    if len(hist) < 2:
        return False
    (_, b0), (_, b1) = hist[0], hist[-1]
    h = float(np.median([b[3] - b[1] for _, b in hist]))
    moved = math.dist(((b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2), ((b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2)) >= PUSH_MOVE * h
    lifted = (b0[3] - min(b[3] for _, b in hist)) >= PUSH_LIFT * h          # bottom of the cup went up = picked up
    return moved and not lifted

def tracker_cfg(kind, fps):
    """Cups: ByteTrack. People: BoT-SORT with appearance re-identification (fixed camera: no motion compensation)."""
    import ultralytics
    base = Path(ultralytics.__file__).parent / "cfg/trackers" / ("bytetrack.yaml" if kind == "cup" else "botsort.yaml")
    cfg = yaml.safe_load(open(base))
    if kind == "cup":
        cfg["track_buffer"] = int(fps * CUP_TRACK_SECONDS)
    else:
        cfg.update(track_buffer=int(fps * PERSON_TRACK_SECONDS), gmc_method="none", with_reid=PERSON_REID, model="auto")
    p = OUT / f"{kind}_tracker.yaml"; yaml.safe_dump(cfg, open(p, "w")); return str(p)

def learned_relation(p):
    k = int(np.argmax(p))
    return REL_CLASSES[k] if REL_CLASSES[k] != "none" and p[k] >= REL_MIN_PROB else "none"

# ---- incident summary: what happened in the window, in words ----
WORDS = {"over": "hand over", "touching": "touched", "holding": "held", "drinking": "drank from", "pushing": "moved / pushed (harmless)"}
def summarise_incident(inc, rel_rows, checks, throws, all_events, fps):
    """Plain-language account of one incident window: who did what to the cup, did the drink change, which alert fired."""
    a, b, cid, owner = inc["start"], inc["end"], inc["cup_id"], inc["owner_id"]
    method = "learned" if ALERT_MODE == "learned" and rel_rows and "learned" in rel_rows[0] else "rule"
    who = lambda p: f"P{p}" + (" (owner)" if p == owner else " (not the owner)" if owner is not None else "")
    per = {}                                                                # person -> {frame: strongest relation of any hand}
    for r in rel_rows:
        if r["cup_id"] == cid and a <= r["frame"] <= b:
            d = per.setdefault(r["person_id"], {})
            d[r["frame"]] = min(d.get(r["frame"], "none"), r[method], key=PRIORITY.index)
    step, merge = REL_EVERY_SECONDS * fps, 1.0 * fps                        # a relation seen again within 1 s = same act
    lines = [f"{inc['trigger'] / fps:.1f} s: " + ", ".join(who(p) for p in inc["people"]) + f" came within reach of cup{cid}"]
    for p in sorted(set(per) | set(inc["people"]), key=lambda p: (p == owner, p)):
        acts = []
        for rel in ("over", "drinking", "holding", "pushing", "touching"):
            fr = sorted(k for k, v in per.get(p, {}).items() if v == rel)
            if not fr:
                continue
            runs = 1 + sum(1 for x, y in zip(fr, fr[1:]) if y - x > merge)
            acts.append(f"{WORDS[rel]} cup{cid} " + (f"{runs}x, " if runs > 1 else "") +
                        f"about {len(fr) * step / fps:.1f} s ({fr[0] / fps:.1f}-{fr[-1] / fps:.1f} s)")
        if acts:
            lines.append(f"{who(p)}: " + "; ".join(acts))
        elif p in inc["people"]:
            lines.append(f"{who(p)}: hand near cup{cid} but did not touch it or go over it")
    for t_ in throws:
        if t_["cup_id"] == cid and a <= t_["start"] <= b:
            lines.append(f"{t_['start_s']:.1f} s: something moved just above cup{cid} with no hand near (experimental)")
    ch = [c for c in checks if c["cup_id"] == cid and c["end_s"] >= a / fps and c["start_s"] <= b / fps]
    for c in ch:
        if c["change_score"] == "":
            lines.append(f"drink: not checked ({c['note']})")
        elif c["comparable"] is not True:
            lines.append("drink: the cup was moved, so before and after can't be compared")
        else:
            lines.append("drink: " + ("CHANGED after the visit" if c["changed"] else "no visible change") + f" (score {c['change_score']})")
    if not ch and CHECK_DRINK_CHANGE:
        lines.append("drink: no hand-free look at the cup yet when the window closed")
    fired = sorted({f"{e['mode']}/{e.get('kind', 'near')} by P{e['person_id']}" for e in all_events
                    if e["cup_id"] == cid and e["start"] <= b and e["last"] >= a and e["mode"] != "distance"})
    for p in inc.get("maybe_owner", []):
        lines.append(f"CHECK: P{p} first appeared after the owner P{owner} went out of view: may be P{owner} back with a new number")
    changed = any(c["changed"] is True for c in ch)
    verdict = ("ALERT: " + ", ".join(fired) if fired else "no alert") + (" + drink changed" if changed else "")
    return {"incident": inc["n"], "cup_id": cid, "owner_id": owner, "people_in_reach": " ".join(f"P{p}" for p in inc["people"]),
            "window_start_s": round(a / fps, 2), "trigger_s": round(inc["trigger"] / fps, 2), "window_end_s": round(b / fps, 2),
            "verdict": verdict, "summary": " | ".join(lines), "clip": inc["clip"], "what really happened": ""}

# ---- drop-in checks ----
from collections import deque
def cup_crop(frame, box):
    """Inside of the cup (middle columns, below the rim), where the drink is."""
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    c = frame[max(0, int(y0 + 0.25 * h)):int(y1 - 0.08 * h), max(0, int(x0 + 0.2 * w)):int(x1 - 0.2 * w)]
    return None if c.size == 0 or min(c.shape[:2]) < 6 else cv2.resize(c, (32, 48))

def cup_signature(frame, box):
    c = cup_crop(frame, box)
    if c is None:
        return None
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)
    hist = cv2.calcHist([lab], [1, 2], None, [8, 8], [0, 256, 0, 256]).ravel(); hist /= hist.sum() + 1e-9
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)
    prof = g.mean(1)
    return {"hist": hist, "L": float(lab[..., 0].mean()), "tex": float(cv2.Laplacian(g, cv2.CV_32F).std()),
            "prof": prof - prof.mean(), "box": list(box), "crop": c}

def mean_signature(sigs):
    sigs = [s for s in sigs if s is not None]
    if not sigs:
        return None
    return {"hist": np.mean([s["hist"] for s in sigs], 0), "L": float(np.mean([s["L"] for s in sigs])),
            "tex": float(np.mean([s["tex"] for s in sigs])), "prof": np.mean([s["prof"] for s in sigs], 0),
            "box": sigs[-1]["box"], "crop": sigs[-1]["crop"]}

def change_score(a, b):
    """0 = same drink, 1 = very different. Largest of four simple measures, each scaled to 0-1."""
    parts = {"colour": float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(a["hist"] * b["hist"]))))),
             "brightness": min(1.0, abs(a["L"] - b["L"]) / 40),
             "texture": min(1.0, abs(a["tex"] - b["tex"]) / max(a["tex"], b["tex"], 4.0)),
             "level": min(1.0, float(np.abs(a["prof"] - b["prof"]).mean()) / 30)}
    ha, hb = a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]
    ca = ((a["box"][0] + a["box"][2]) / 2, (a["box"][1] + a["box"][3]) / 2); cb = ((b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2)
    comparable = math.dist(ca, cb) <= 0.3 * max(ha, 1) and abs(hb / max(ha, 1) - 1) <= 0.25   # cup moved -> background through the glass changed
    return max(parts.values()), parts, comparable

def process(video):
    cup_model, pose_model = YOLO(CUP_WEIGHTS), YOLO(POSE_WEIGHTS)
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
    own, motion = Ownership(fps), MotionMemory(fps)
    evs = {"distance": RelEvents(fps, MIN_EVENT_SECONDS)}
    for m in METHODS:
        evs[m + "/over"], evs[m + "/touch"] = RelEvents(fps, OVER_MIN_SECONDS), RelEvents(fps, TOUCH_MIN_SECONDS)
    every = max(1, round((COLLECT_EVERY_SECONDS if COLLECT_PAIRS else REL_EVERY_SECONDS) * fps))
    hold = REL_HOLD_SECONDS * fps
    rel_state = {m: {} for m in METHODS}                                  # method -> (cup, person) -> {"f", "rel", "p"}
    rel_rows, last_rel, rel_runs, rel_time = [], -10 ** 9, 0, 0.0
    snap_src, snapped = {}, set()
    col_feats, col_kinds, col_pairs, n_samples = [], [], [], 0           # COLLECT_PAIRS data
    pair_dir = OUT / f"relation_data_{stem}" / "images"
    if COLLECT_PAIRS:
        pair_dir.mkdir(parents=True, exist_ok=True)
    cupst, checks, throws, open_throw = {}, [], [], {}                      # drop-in checks
    cup_hist = {}                                                           # cup -> last 1.5 s of boxes (pushing vs picking up)
    first_seen, last_seen = {}, {}                                          # person -> frame (spots possible identity switches)
    need_after = max(2, round(CHANGE_AFTER_SECONDS * fps / PROCESS_EVERY))
    prev_gray, prev_box, ms = None, {}, min(1.0, 960 / max(W, H))
    changed_until, motion_zone = {}, {}
    chk_dir = OUT / f"{stem}_drink_checks"; chk_dir.mkdir(exist_ok=True)

    def finish_visit(cid, v, after, note=""):
        before = v["before"]
        row = {"cup_id": cid, "owner_id": v["owner_id"], "people": " ".join(sorted(map(str, v["people"]))),
               "start_s": round(v["start"] / fps, 2), "end_s": round(v["last"] / fps, 2), "trigger": v["trigger"],
               "change_score": "", "colour": "", "brightness": "", "texture": "", "level": "", "comparable": "",
               "owner_touched_before_after_picture": v.get("owner_touched", False), "changed": "", "note": note,
               "image": "", "really dropped in (y/n)": ""}
        if before is None or after is None:
            row["note"] = note or "no hand-free picture " + ("before" if before is None else "after")
        else:
            sc, parts, comparable = change_score(before, after)
            row.update(change_score=round(sc, 3), **{k: round(x, 3) for k, x in parts.items()}, comparable=comparable,
                       changed=bool(comparable and sc >= CHANGE_THRESH))
            img = np.hstack([cv2.resize(before["crop"], (128, 192)), np.full((192, 6, 3), 255, np.uint8), cv2.resize(after["crop"], (128, 192))])
            name = f"{stem}_cup{cid}_{v['start'] / fps:07.2f}s_score{sc:.2f}.jpg"
            cv2.imwrite(str(chk_dir / name), img); row["image"] = name
            if row["changed"]:
                changed_until[cid] = f + 5 * fps
        checks.append(row)

    out_size = (int(W * s), int(H * s))
    pre_buf = deque(maxlen=max(1, round(PRE_SECONDS * fps / PROCESS_EVERY)))    # last PRE_SECONDS of drawn frames
    incidents, open_inc = [], {}                                                # cup -> open incident
    inc_dir = OUT / f"{stem}_incidents"; inc_dir.mkdir(exist_ok=True)

    def open_incident(cid, pid, owner):
        inc = {"n": len(incidents) + 1, "cup_id": cid, "people": {pid: f}, "owner_id": owner, "trigger": f,
               "start": f - len(pre_buf) * PROCESS_EVERY, "last_near": f, "writer": None, "clip": ""}
        if SAVE_INCIDENT_CLIPS:
            inc["clip"] = f"{stem}_incident{inc['n']:02d}_cup{cid}_{f / fps:07.2f}s.mp4"
            inc["writer"] = cv2.VideoWriter(str(inc_dir / inc["clip"]), cv2.VideoWriter_fourcc(*"mp4v"), fps / PROCESS_EVERY, out_size)
            for fr in pre_buf:
                inc["writer"].write(fr)
        incidents.append(inc); open_inc[cid] = inc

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
        people = people_reg.resolve(f, frame, pdets)
        hands = {people_reg.map[t]: hand_regions(k, c, people_reg.map[t]) for t, (k, c) in hands_of.items()}
        kpts_of = {people_reg.map[t]: kc for t, kc in hands_of.items()}
        for pid in people:
            first_seen.setdefault(pid, f); last_seen[pid] = f
        cdets = []
        if cups.boxes.id is not None:
            cdets = list(zip(cups.boxes.id.int().tolist(), cups.boxes.xyxy.cpu().numpy().tolist()))
        cup_now = cups_reg.resolve(f, frame, cdets)
        motion.add(f, cup_now, hands)
        for cid, box in cup_now.items():
            cup_hist.setdefault(cid, deque(maxlen=max(2, round(1.5 * fps / PROCESS_EVERY)))).append((f, list(box)))

        # ---- distances (unchanged): each hand only counts for its nearest cup ----
        dist, nearest_cup = {}, {}
        for pid, hs in hands.items():
            for side, hx, hy, r in hs:
                for cid, box in cup_now.items():
                    d = circle_box_distance(hx, hy, r, box)
                    dist[(cid, pid, side)] = d
                    rows.append({"frame": f, "time_s": round(f / fps, 3), "cup_id": cid, "person_id": pid, "hand": side,
                                 "dist_px": round(d, 1), "near_limit_px": round(near_limit(box), 1)})
                    if (pid, side) not in nearest_cup or d < dist[(nearest_cup[(pid, side)], pid, side)]:
                        nearest_cup[(pid, side)] = cid
        pdist = {}
        for (cid, pid, side), d in dist.items():
            pdist[(cid, pid)] = min(pdist.get((cid, pid), 1e9), d)

        # ---- relation stage: SAM masks + features for the hands / cups / people involved, one relation per hand->cup pair ----
        if USE_RELATIONS and f - last_rel >= every and find_pairs(cup_now, hands):
            t0 = time.time()
            A = analyse(frame, cup_now, people, hands, kpts_of, SEG, motion, f)
            last_rel, rel_runs = f, rel_runs + 1
            probs = head_predict(HEAD, A, DEVICE) if HEAD is not None else None
            rel_time += time.time() - t0
            per = {m: {} for m in METHODS}                                 # (cup, person) -> [(rel, p, pair)]
            for k, pr in enumerate(A["pairs"]):
                pushed = is_pushed(cup_hist.get(pr["cid"], []))
                push = lambda r_: "pushing" if pushed and r_ in ("holding", "touching") else r_   # slid along the table, not picked up
                rel = {"rules": (push(pr["rule"]), 1.0)}
                if probs is not None:
                    lr = learned_relation(probs[k]); rel["learned"] = (push(lr), float(probs[k][REL_CLASSES.index(lr)]))
                for m in METHODS:
                    per[m].setdefault((pr["cid"], pr["pid"]), []).append((*rel[m], pr))
                owner = own.owner.get(pr["cid"])
                rel_rows.append({"frame": f, "time_s": round(f / fps, 3), "cup_id": pr["cid"], "person_id": pr["pid"], "hand": pr["side"],
                                 "owner_id": owner, "is_owner": "" if owner is None else owner == pr["pid"], "rule": rel["rules"][0],
                                 **({"learned": rel["learned"][0], **{f"p_{c}": round(float(v), 3) for c, v in zip(REL_CLASSES, probs[k])}}
                                    if probs is not None else {}),
                                 **{g: round(float(v), 3) for g, v in zip(GEO_NAMES, pr["geo"])}})
                if COLLECT_PAIRS:
                    img_name = f"{stem}_f{f:06d}_P{pr['pid']}{pr['side']}_cup{pr['cid']}.jpg"
                    cv2.imwrite(str(pair_dir / img_name), draw_pair(frame, A, pr, f"{stem} t={f / fps:.1f}s P{pr['pid']}{pr['side']} cup{pr['cid']}  rule: {pr['rule']}"))
                    col_pairs.append({"source": stem, "sample": n_samples, "frame": f, "time_s": round(f / fps, 3),
                                      "person_id": pr["pid"], "hand": pr["side"], "cup_id": pr["cid"], "owner_id": owner,
                                      "is_owner": "" if owner is None else owner == pr["pid"],
                                      "hand_obj": len(col_kinds) + pr["hand_i"], "cup_obj": len(col_kinds) + pr["cup_i"],
                                      **{f"geo_{g}": float(v) for g, v in zip(GEO_NAMES, pr["geo"])},
                                      "rule": pr["rule"], "label": pr["rule"], "reviewed": "", "image": img_name})
            if COLLECT_PAIRS:
                col_feats.append(A["feats"].astype(np.float16)); col_kinds += [(n_samples, int(k)) for k in A["kinds"]]
                n_samples += 1
            for m in METHODS:
                for (cid, pid), lst in per[m].items():
                    rel, p, pr = min(lst, key=lambda x: PRIORITY.index(x[0]))
                    rel_state[m][(cid, pid)] = {"f": f, "rel": rel, "p": p}
                    if m == METHODS[-1]:
                        if rel in ("holding", "drinking"):
                            own.add_votes(cid, pid, OWNER_VOTES)
                        if SAVE_SNAPSHOTS and rel != "none" and own.owner.get(cid) not in (None, pid):
                            snap_src[(cid, pid)] = draw_pair(frame, A, pr, f"P{pid} {rel} cup{cid} (owner P{own.owner.get(cid)})  t={f / fps:.1f}s", 640)
        fresh = lambda m, c, p: (lambda st: st if st is not None and f - st["f"] <= hold else None)(rel_state[m].get((c, p)))

        # ---- ownership + alert rules ----
        active = {k: set() for k in evs}
        rel_seen = {m: {} for m in METHODS}
        near_info, near_of = [], {}
        for cid, box in cup_now.items():
            lim = near_limit(box)
            best = {}
            for pid, hs in hands.items():
                for side, hx, hy, r in hs:
                    d = dist[(cid, pid, side)]
                    if d <= lim and nearest_cup[(pid, side)] == cid:
                        best[pid] = min(best.get(pid, 1e9), d)
                        near_info.append((cid, pid, hx, hy, box))
            closest = min(best, key=best.get) if best else None
            owner = own.update(f, cid, closest)
            near_of[cid] = (set(best), owner)
            if owner is None or f - own.assigned_at.get(cid, f) < ALERT_GRACE_SECONDS * fps:
                continue
            for pid in best:                                                # old distance-only rule
                if pid != owner and not (REQUIRE_OWNER_AWAY and owner in best):
                    active["distance"].add((cid, pid))
            for m in METHODS:
                so = fresh(m, cid, owner)
                owner_on = owner in best or (so is not None and so["rel"] in CONTACT)
                for (c, p) in list(rel_state[m]):
                    st = fresh(m, c, p)
                    if c != cid or p == owner or st is None:
                        continue
                    if st["rel"] == "over":
                        active[m + "/over"].add((c, p)); rel_seen[m][(c, p)] = "over"
                    elif st["rel"] in CONTACT and st["rel"] != "pushing" and not (REQUIRE_OWNER_AWAY and owner_on):   # pushing a cup is harmless
                        active[m + "/touch"].add((c, p)); rel_seen[m][(c, p)] = st["rel"]
        own.retire_lost(f, cups_reg)

        # ---- drop-in check 2 (experimental): motion just above the opening with no hand near ----
        thrown_now = set(); motion_zone.clear()
        if CHECK_NOHAND_MOTION:
            g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (0, 0), fx=ms, fy=ms), cv2.COLOR_BGR2GRAY), (5, 5), 0)
            if prev_gray is not None and prev_gray.shape == g.shape:
                moving = cv2.absdiff(g, prev_gray) > 20
                for cid, box in cup_now.items():
                    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
                    zone = [x0 - 0.25 * w, y0 - 1.0 * h, x1 + 0.25 * w, y0 + 0.1 * h]
                    rim = [x0, y0 - 0.2 * h, x1, y0 + 0.1 * h]
                    pb = prev_box.get(cid)
                    if pb is None or math.dist(((pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2), ((x0 + x1) / 2, (y0 + y1) / 2)) > 0.1 * h:
                        continue                                            # the cup itself moved
                    if any(circle_box_distance(hx, hy, r, zone) <= 0 for hs in hands.values() for _, hx, hy, r in hs):
                        continue                                            # a hand is there: that's check 1's job
                    frac = lambda b: float(moving[max(0, int(b[1] * ms)):max(0, int(b[3] * ms)), max(0, int(b[0] * ms)):max(0, int(b[2] * ms))].mean() or 0) \
                        if int(b[3] * ms) > max(0, int(b[1] * ms)) and int(b[2] * ms) > max(0, int(b[0] * ms)) else 0.0
                    fz, fr = frac(zone), frac(rim)
                    if fz >= MOTION_MIN_FRAC and fr >= MOTION_MIN_FRAC:
                        thrown_now.add(cid); motion_zone[cid] = zone
                        t_ = open_throw.get(cid)
                        if t_ is not None and f - t_["last"] <= fps:
                            t_["last"] = f; t_["max_frac"] = max(t_["max_frac"], round(min(fz, fr), 3))
                        else:
                            open_throw[cid] = t_ = {"cup_id": cid, "owner_id": own.owner.get(cid), "start": f, "last": f, "max_frac": round(min(fz, fr), 3)}
                            throws.append(t_)
                            cv2.imwrite(str(chk_dir / f"{stem}_motion_cup{cid}_{f / fps:07.2f}s.jpg"),
                                        cv2.rectangle(frame.copy(), (int(zone[0]), int(zone[1])), (int(zone[2]), int(zone[3])), (0, 255, 255), 3))
            prev_gray = g
        prev_box = dict(cup_now)

        # ---- drop-in check 1: did the drink change after a non-owner's hand (or a no-hand motion) was at the cup? ----
        if CHECK_DRINK_CHANGE:
            for cid, box in cup_now.items():
                near, owner = near_of.get(cid, (set(), None))
                st = cupst.setdefault(cid, {"clean": deque(maxlen=need_after), "visit": None, "after": []})
                others = {p for p in near if p != owner} if owner is not None else set()
                v = st["visit"]
                if others or cid in thrown_now:
                    if v is None:
                        v = st["visit"] = {"owner_id": owner, "people": set(), "start": f, "before": mean_signature(st["clean"]),
                                           "trigger": "hand" if others else "no-hand motion"}
                    v["people"] |= {f"P{p}" for p in others} or {"(no hand)"}; v["last"] = f; st["after"] = []
                elif not near:                                              # nobody's hand at the cup: a clean look at the drink
                    sig = cup_signature(frame, box)
                    if v is not None:
                        st["after"].append(sig)
                        if len([s for s in st["after"] if s is not None]) >= need_after:
                            finish_visit(cid, v, mean_signature(st["after"])); st["visit"], st["after"] = None, []
                            st["clean"].clear()
                    elif sig is not None:
                        st["clean"].append(sig)
                else:                                                       # only the owner's hand: wait (drinking changes the level)
                    st["after"] = []
                    if v is not None:
                        v["owner_touched"] = True
                if v is not None and st["visit"] is not None and f - v["last"] > 10 * fps:
                    finish_visit(cid, v, None, "no hand-free picture within 10 s after the visit"); st["visit"] = None

        min_dist ={k: pdist.get(k, 1e9) for k in set().union(*active.values())}
        for k, e in evs.items():
            e.update(f, active[k], min_dist, rel_seen.get(k.split("/")[0]))
        alerts = evs["distance"].alerting(f) if ALERT_MODE == "distance" else \
                 evs[ALERT_MODE + "/over"].alerting(f) | evs[ALERT_MODE + "/touch"].alerting(f)
        if SAVE_SNAPSHOTS:
            for key in alerts:
                ev = next(e for k, e in evs.items() if k.startswith(ALERT_MODE) and key in e.open)
                ev_key = (key, ev.open[key]["start"])
                if ev_key not in snapped and key in snap_src:
                    snapped.add(ev_key)
                    cv2.imwrite(str(OUT / f"{stem}_alert_cup{key[0]}_P{key[1]}_{f / fps:07.2f}s.jpg"), snap_src[key])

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
        shown = METHODS[-1] if ALERT_MODE == "distance" and METHODS else ALERT_MODE
        for cid, box in cup_now.items():
            owner = own.owner.get(cid)
            red = cid in alert_cups
            c = (0, 0, 255) if red else col(owner)
            cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), c, t * (2 if red else 1))
            label = f"cup{cid} owner P{owner}" if owner is not None else f"cup{cid} owner ?"
            cv2.putText(img, label, (int(box[0]), int(box[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6 / s, c, t)
            if changed_until.get(cid, -1) >= f:
                cv2.putText(img, "drink changed?", (int(box[0]), int(box[1]) - int(34 / s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 / s, (0, 140, 255), t)
            if cid in motion_zone:
                z = motion_zone[cid]
                cv2.rectangle(img, (int(z[0]), int(z[1])), (int(z[2]), int(z[3])), (0, 255, 255), t)
            if shown in rel_state:                                       # relations under the cup, e.g. "P2 over"
                rels = [(p, st["rel"]) for (cc, p) in rel_state[shown] if cc == cid
                        and (st := fresh(shown, cc, p)) is not None and st["rel"] != "none"]
                for i, (p, r_) in enumerate(sorted(rels, key=lambda x: PRIORITY.index(x[1]))[:2]):
                    cv2.putText(img, f"P{p} {r_}", (int(box[0]), int(box[3] + (i + 1) * 26 / s)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6 / s, col(p), t)
        if alerts:
            msg = "POTENTIAL SPIKING: " + ", ".join(f"P{p} at cup{c}" for c, p in sorted(alerts))
            cv2.putText(img, msg, (20, int(60 / s)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 / s, (0, 0, 255), t + 1)
        cv2.putText(img, f"{f / fps:6.2f}s  alerts: {ALERT_MODE}", (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8 / s, (255, 255, 255), t)
        small = cv2.resize(img, out_size)
        writer.write(small)

        # ---- incidents: a non-owner within reach (the distance alert) opens one; the window runs until POST_SECONDS after ----
        for cid, pid in active["distance"]:
            if cid in open_inc:
                open_inc[cid]["last_near"] = f; open_inc[cid]["people"].setdefault(pid, f)
            else:
                open_incident(cid, pid, own.owner.get(cid))
        for key, inc in list(open_inc.items()):
            if inc["writer"] is not None:
                inc["writer"].write(small)
            if f - inc["last_near"] >= POST_SECONDS * fps:
                inc["end"] = f
                if inc["writer"] is not None:
                    inc["writer"].release(); inc["writer"] = None
                del open_inc[key]
        pre_buf.append(small)
        if f % (PROCESS_EVERY * 100) == 0:
            print(f"  {stem}: frame {f}/{n}  cups={len(cup_now)} people={len(people)} relation runs={rel_runs} alerts={len(alerts)}")
    cap.release(); writer.release()

    all_events = []
    for k, e_ in evs.items():
        for e in e_.finish():
            e.update(mode=k.split("/")[0], kind=(k.split("/") + ["near"])[1], start_s=round(e["start"] / fps, 2),
                     end_s=round(e["last"] / fps, 2), duration_s=round((e["last"] - e["start"] + 1) / fps, 2),
                     owner_id=own.owner.get(e["cup_id"]), min_dist_px=round(e.pop("min_dist_px"), 1),
                     relations=" ".join(sorted(e.get("relations", []))))
            all_events.append(e)
    all_events.sort(key=lambda e: (e["mode"], e["start"]))

    # ---- drop-in checks: close open visits, link them to the alerts, save ----
    for cid, st in cupst.items():
        if st["visit"] is not None:
            finish_visit(cid, st["visit"], mean_signature(st["after"]) if any(s is not None for s in st["after"]) else None,
                         "video ended" if not st["after"] else "video ended: short after picture")
    for t_ in throws:
        t_.update(start_s=round(t_["start"] / fps, 2), end_s=round(t_["last"] / fps, 2))
        ch = [c for c in checks if c["cup_id"] == t_["cup_id"] and c["start_s"] <= t_["end_s"] + 1 and c["end_s"] >= t_["start_s"] - 1]
        t_["drink_change_after"] = max([c["change_score"] for c in ch if c["change_score"] != ""], default="")
    for e in all_events:                                                    # alert + drink changed afterwards = stronger alert
        ch = [c for c in checks if c["cup_id"] == e["cup_id"] and f"P{e['person_id']}" in c["people"].split()
              and c["start_s"] <= e["end_s"] + 1 and c["end_s"] >= e["start_s"] - 1 and c["change_score"] != ""]
        e["drink_change"] = max([c["change_score"] for c in ch], default="")
        e["drink_changed"] = any(c["changed"] is True for c in ch) if ch else ""
    with open(OUT / f"{stem}_drink_checks.csv", "w", newline="") as fh:
        fields = ["cup_id", "owner_id", "people", "trigger", "start_s", "end_s", "change_score", "changed", "colour", "brightness", "texture",
                  "level", "comparable", "owner_touched_before_after_picture", "note", "image", "really dropped in (y/n)"]
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(checks)
    with open(OUT / f"{stem}_nohand_motion.csv", "w", newline="") as fh:
        fields = ["cup_id", "owner_id", "start_s", "end_s", "max_frac", "drink_change_after", "something thrown in (y/n)"]
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(throws)
    if COLLECT_PAIRS:                                                       # events for labelling go into the relation data zip too
        ev_dir = pair_dir.parent / "events"; ev_dir.mkdir(parents=True, exist_ok=True)
        for p in [OUT / f"{stem}_drink_checks.csv", OUT / f"{stem}_nohand_motion.csv", *chk_dir.glob("*.jpg")]:
            shutil.copy(p, ev_dir / p.name)
    for inc in open_inc.values():                                           # video ended inside a window
        inc["end"] = f
        if inc["writer"] is not None:
            inc["writer"].release(); inc["writer"] = None
    for inc in incidents:                                                   # a "stranger" who appeared just after the owner left view
        o = inc["owner_id"]
        inc["maybe_owner"] = [p for p in inc["people"] if o is not None and first_seen.get(p, 0) >= inc["trigger"] - 5 * fps
                              and o not in inc["people"] and last_seen.get(o, -10 ** 9) < first_seen.get(p, 0)]
    inc_rows = [summarise_incident(inc, rel_rows, checks, throws, all_events, fps) for inc in incidents]
    for r in inc_rows:                                                      # mp4v -> h264 so the clips play in a browser
        if r["clip"]:
            src = inc_dir / r["clip"]; tmp = src.with_suffix(".h264.mp4")
            if os.system(f'ffmpeg -y -loglevel error -i "{src}" -c:v libx264 -pix_fmt yuv420p -crf 25 "{tmp}"') == 0 and tmp.exists():
                tmp.replace(src)
    with open(OUT / f"{stem}_incidents.csv", "w", newline="") as fh:
        fields = ["incident", "cup_id", "owner_id", "people_in_reach", "window_start_s", "trigger_s", "window_end_s", "verdict", "summary",
                  "clip", "what really happened"]
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(inc_rows)
    with open(OUT / f"{stem}_incidents.txt", "w") as fh:
        for r in inc_rows:
            fh.write(f"Incident {r['incident']}  ({r['window_start_s']}-{r['window_end_s']} s, clip {r['clip'] or '-'})\n  " +
                     r["summary"].replace(" | ", "\n  ") + f"\n  -> {r['verdict']}\n\n")
    print(f"  {stem}: {len(inc_rows)} incidents (non-owner within reach), summaries in {stem}_incidents.txt")
    for r in inc_rows[:10]:
        print(f"   #{r['incident']} {r['window_start_s']}-{r['window_end_s']} s: {r['summary']}  -> {r['verdict']}")
    if COLLECT_PAIRS:
        shutil.copy(OUT / f"{stem}_incidents.csv", pair_dir.parent / "events" / f"{stem}_incidents.csv")
    scores = [c["change_score"] for c in checks if c["change_score"] != ""]
    print(f"  {stem}: {len(checks)} non-owner visits checked for a drink change ({sum(c['changed'] is True for c in checks)} changed, "
          f"scores {np.percentile(scores, [50, 90, 100]).round(2).tolist() if scores else '-'} = median / 90% / max); "
          f"{len(throws)} no-hand motion candidates")
    final = OUT / f"{stem}_tracked.mp4"
    os.system(f'ffmpeg -y -loglevel error -i "{raw}" -c:v libx264 -pix_fmt yuv420p -crf 23 "{final}" && rm "{raw}"')
    if not final.exists():
        shutil.move(raw, final)
    with open(OUT / f"{stem}_distances.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "time_s", "cup_id", "person_id", "hand", "dist_px", "near_limit_px"])
        w.writeheader(); w.writerows(rows)
    with open(OUT / f"{stem}_alerts.csv", "w", newline="") as fh:
        fields = ["mode", "kind", "cup_id", "owner_id", "person_id", "start_s", "end_s", "duration_s", "relations",
                  "drink_change", "drink_changed", "min_dist_px", "start", "last", "correct (y/n)"]
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(all_events)
    if rel_rows:
        with open(OUT / f"{stem}_relations.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rel_rows[0])); w.writeheader(); w.writerows(rel_rows)
    if COLLECT_PAIRS and not col_pairs:
        shutil.make_archive(str(OUT / f"relation_data_{stem}"), "zip", pair_dir.parent)
    if COLLECT_PAIRS and col_pairs:                                       # training data from this video
        d = pair_dir.parent
        np.savez_compressed(d / "features.npz", feats=np.concatenate(col_feats), obj_sample=np.array([a for a, _ in col_kinds]),
                            obj_kind=np.array([b for _, b in col_kinds]))
        with open(d / "pairs.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(col_pairs[0])); w.writeheader(); w.writerows(col_pairs)
        shutil.make_archive(str(OUT / f"relation_data_{stem}"), "zip", d)
        print(f"  collected {len(col_pairs)} pairs -> relation_data_{stem}.zip (labels = rule guesses: check them before training)")
    summary = {"owners": {f"cup{c}": f"P{p}" for c, p in sorted(own.owner.items())},
               "ownership_log": [{**e, "time_s": round(e["frame"] / fps, 2)} for e in own.log],
               "cups_seen": len(cups_reg.ents), "people_seen": len(people_reg.ents),
               "relation_runs": rel_runs, "relation_seconds": round(rel_time, 1),
               "alerts_per_rule": {m: sum(e["mode"] == m for e in all_events) for m in MODES}}
    json.dump(summary, open(OUT / f"{stem}_owners.json", "w"), indent=1)
    print(f"{stem}: {summary['cups_seen']} cups, {summary['people_seen']} people; owners {summary['owners']}; "
          f"relations computed {rel_runs} times ({rel_time:.0f} s); alerts per rule {summary['alerts_per_rule']}")
    for e in all_events:
        if e["mode"] == ALERT_MODE:
            print(f"   ALERT cup{e['cup_id']} (owner P{e['owner_id']}) by P{e['person_id']} {e['start_s']}-{e['end_s']} s [{e['kind']}: {e['relations']}]"
                  f" drink change {e['drink_change'] or '-'}{' CHANGED' if e['drink_changed'] is True else ''}")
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

md(r"""
## 6. Compare the alert rules
Only for videos listed in `GROUND_TRUTH`: a staged act is *caught* if an alert overlaps it (± `GT_TOLERANCE_S`);
an alert that overlaps no staged act is a *false alert*. Also shows how often each relation was predicted for owners vs others.
""")
code(r'''
import pandas as pd
for v in VIDEOS:
    stem = Path(v).stem
    rel = OUT / f"{stem}_relations.csv"
    if rel.exists():
        df = pd.read_csv(rel)
        df["who"] = df["is_owner"].astype(str).map({"True": "owner", "False": "not owner"}).fillna("owner unknown")
        for m in [c for c in ("rule", "learned") if c in df]:
            print(f"\n{stem}: {m} relations (hand-cup pairs examined)")
            display(pd.crosstab(df["who"], df[m]))

def score(alerts, gt, tol):
    caught = sum(any(a_s <= g_e + tol and a_e >= g_s - tol for a_s, a_e in alerts) for g_s, g_e in gt)
    false = sum(not any(a_s <= g_e + tol and a_e >= g_s - tol for g_s, g_e in gt) for a_s, a_e in alerts)
    return caught, len(gt) - caught, false

table = []
for v in VIDEOS:
    stem = Path(v).stem
    if stem not in GROUND_TRUTH or not (OUT / f"{stem}_alerts.csv").exists():
        continue
    al = pd.read_csv(OUT / f"{stem}_alerts.csv")
    for m in MODES:
        a = al[al["mode"] == m] if len(al) else al
        c, miss, fa = score(list(zip(a.get("start_s", []), a.get("end_s", []))), GROUND_TRUTH[stem], GT_TOLERANCE_S)
        table.append({"video": stem, "rule": m, "staged acts": len(GROUND_TRUTH[stem]), "caught": c, "missed": miss, "false alerts": fa})
        if m != "distance" and "drink_changed" in a:                # same alerts, kept only when the drink changed afterwards
            a2 = a[a["drink_changed"].astype(str) == "True"]
            c, miss, fa = score(list(zip(a2["start_s"], a2["end_s"])), GROUND_TRUTH[stem], GT_TOLERANCE_S)
            table.append({"video": stem, "rule": m + " + drink changed", "staged acts": len(GROUND_TRUTH[stem]), "caught": c, "missed": miss, "false alerts": fa})
    nh = OUT / f"{stem}_nohand_motion.csv"
    if nh.exists():
        a = pd.read_csv(nh)
        c, miss, fa = score(list(zip(a["start_s"], a["end_s"])), GROUND_TRUTH[stem], GT_TOLERANCE_S)
        table.append({"video": stem, "rule": "no-hand motion (experimental)", "staged acts": len(GROUND_TRUTH[stem]), "caught": c, "missed": miss, "false alerts": fa})
if table:
    t = pd.DataFrame(table)
    tot = t.groupby("rule")[["staged acts", "caught", "missed", "false alerts"]].sum().reset_index()
    display(t); print("TOTAL"); display(tot)
    tot.to_csv(OUT / "evaluation.csv", index=False)
else:
    print("\nNo GROUND_TRUTH filled in: nothing to score.")
''')

md("## 7. Save and download the results")
code(old[10].replace('if p.suffix != ".yaml" and not any(', 'if p.is_file() and p.suffix != ".yaml" and not p.name.startswith("relation_data_") and not any(')
             .replace("    for p in OUT.iterdir():\n        zf.write(p, p.name)", "    for p in OUT.rglob('*'):\n        if p.is_file() and (p.parent == OUT or not p.relative_to(OUT).parts[0].startswith('relation_data_')):\n            zf.write(p, str(p.relative_to(OUT)))"))

md("## 8. Watch the results here")
code(sub(old[12], 'display(df[["cup_id", "owner_id", "person_id", "start_s", "end_s", "duration_s"]] if len(df) else HTML("<i>no alerts</i>"))',
         '''df = df[df["mode"] == ALERT_MODE] if len(df) else df
    display(df[["kind", "cup_id", "owner_id", "person_id", "start_s", "end_s", "duration_s", "relations"]] if len(df) else HTML("<i>no alerts</i>"))
    from IPython.display import Image as IPImage
    for snap in sorted(OUT.glob(f"{stem}_alert_*.jpg"))[:6]:       # what the relation stage saw at each alert
        print(snap.name); display(IPImage(str(snap), width=480))
    inc = OUT / f"{stem}_incidents.txt"
    if inc.exists():                                                 # what happened in each incident window, in words
        print("\nINCIDENTS (non-owner within reach) and what happened:\n"); print(inc.read_text()[:6000] or "none")'''))

md(r"""
## Reading the output
- `*_tracked.mp4`: cups with owners, hand circles, and the relation of nearby people written under each cup (e.g. `P2 over`).
- `*_alerts.csv`: one row per alert and per rule (`mode` = distance / rules / learned, `kind` = over / touch). Fill the
  `correct (y/n)` column while watching the video: that's your alert precision for the paper.
- `*_relations.csv`: every hand-cup pair examined: rule relation, learned relation + probabilities, and all mask measurements.
- `*_alert_*.jpg`: hand mask (red) and cup mask (blue) at each alert, with the relation: figures for the paper.
- `*_incidents.txt` / `*_incidents.csv` + `*_incidents/`: one entry per incident with the action summary, the verdict and a clip of
  the window. Fill `what really happened` while watching the clips.
- `*_drink_checks.csv` + `*_drink_checks/`: one row per non-owner visit with the change score and a before | after picture
  of the drink. `*_nohand_motion.csv`: experimental throw candidates. Fill the `(y/n)` columns on staged clips to tune
  `CHANGE_THRESH` / `MOTION_MIN_FRAC`.
- `relation_data_*.zip` (only with `COLLECT_PAIRS = True`): new training pairs from your video, pre-labelled by the rules.

## Limits (say them in the paper)
- Drink change: lighting changes, a person passing behind a clear glass, or the cup being moved also change the picture
  (a moved cup is marked `comparable = False`). Clear powders / liquids in a clear drink may change nothing visible.
- One camera, 2D: a hand **in front of** a cup can look like it's **over** it. Camera height/angle matters; a high camera helps.
- Hands come from the pose wrists; SAM turns that region into a mask, but a hand hidden behind a glass can't be seen.
- The relation head is only as good as its training pairs: report its held-out scores from the training notebook, and the alert
  table above, not more. An alert is a moment for a person to review, not proof of spiking.
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(True),
                 **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells]}
json.dump(nb, open(out_nb, "w"), indent=1)
print("wrote", out_nb, len(cells), "cells")
