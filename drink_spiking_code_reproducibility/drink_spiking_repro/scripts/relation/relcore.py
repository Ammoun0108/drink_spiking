# ===== Drink Guardian relation core (shared by the dataset builder, the training notebook and the run notebook) =====
# Relate-Anything-style: every object (hand, cup, person) gets a SAM mask and a 256-d SAM feature; every hand->cup pair
# gets geometry measured on those masks; a small relation head (trained on our labels) classifies each pair.
# Without a trained head, the same measurements give a rule-based relation (also used to pre-label the training data).
import math, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from collections import deque

REL_CLASSES = ["none", "touching", "holding", "over", "drinking"]
ACTING = ["touching", "holding", "over", "drinking"]          # relations that mean "this hand is acting on this cup"
KINDS = {"hand": 0, "cup": 1, "person": 2}
GEO_NAMES = ["dx", "dy", "hand_size", "cup_aspect", "gap", "contact", "over_frac", "hand_area",
             "cup_move", "follow", "mouth_dist", "has_motion", "mask_ok"]
N_GEO = len(GEO_NAMES)

RULES = dict(            # all lengths are in CUP HEIGHTS so the rules work at any zoom / resolution
    gate=1.0,            # a hand->cup pair is examined when the hand circle is within this distance of the cup box
    touch_dilate=0.05,   # hand mask grown by this much before testing contact with the cup mask
    touch_min=0.02,      # contact = overlap / cup-mask area must reach this to count as touching
    over_range=1.0,      # "over": hand pixels between the rim and this far above it, inside the cup's width ...
    over_min=0.25,       # ... must be at least this fraction of the hand mask
    hold_window_s=0.6,   # holding: over the last 0.6 s ...
    hold_move=0.15,      # ... the cup moved at least this much ...
    hold_follow=0.5,     # ... and the hand moved the same way (follow score >= 0.5)
    drink_dist=0.6,      # drinking: touching and the cup within this distance of the mouth (from pose nose/eyes)
)

def circle_box_gap(cx, cy, r, box):
    x1, y1, x2, y2 = box
    return max(0.0, math.hypot(max(x1 - cx, 0, cx - x2), max(y1 - cy, 0, cy - y2)) - r)

def point_box_gap(px, py, box):
    x1, y1, x2, y2 = box
    return math.hypot(max(x1 - px, 0, px - x2), max(y1 - py, 0, py - y2))

class Segmenter:
    """Off-the-shelf Segment Anything (Ultralytics 'sam_b.pt', no fine-tuning): box + point prompts -> one mask per
    object, and a 256-d feature per object = SAM's image embedding averaged inside that object's mask."""
    def __init__(self, weights="sam_b.pt"):
        from ultralytics.models.sam import Predictor as SAMPredictor
        self.p = SAMPredictor(overrides=dict(conf=0.0, task="segment", mode="predict", imgsz=1024, model=weights,
                                             verbose=False, save=False))
    @torch.no_grad()
    def __call__(self, img_bgr, boxes, points, labels):
        self.p.set_image(img_bgr)
        r = self.p(bboxes=np.asarray(boxes, np.float32), points=np.asarray(points, np.float32)[:, None, :],
                   labels=np.asarray(labels, np.int32)[:, None])[0]
        H, W = img_bgr.shape[:2]
        masks = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else np.zeros((len(boxes), H, W), bool)
        if len(masks) != len(boxes):                       # never expected with conf=0, but keep shapes consistent
            masks = np.zeros((len(boxes), H, W), bool)
        Fm = self.p.features[0].float()                    # (256, 64, 64) embedding of the 1024x1024 letterboxed image
        feats = np.stack([self._pool(Fm, m) for m in masks])
        self.p.reset_image()
        return masks, feats
    @staticmethod
    def _pool(Fm, m):
        h, w = m.shape
        s = 1024 / max(h, w)
        gw, gh = max(1, round(w * s / 16)), max(1, round(h * s / 16))
        g = cv2.resize(m.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        Wg = np.zeros((64, 64), np.float32); Wg[:min(gh, 64), :min(gw, 64)] = g[:64, :64]
        if Wg.sum() < 1e-3:
            return np.zeros(Fm.shape[0], np.float32)
        Wt = torch.as_tensor(Wg, device=Fm.device)
        return ((Fm * Wt).sum((1, 2)) / Wt.sum()).cpu().numpy().astype(np.float32)

class MotionMemory:
    """Recent centre positions of every cup and every hand (one entry per processed frame), for the 'holding' test."""
    def __init__(self, fps):
        self.fps, self.cups, self.hands = fps, {}, {}
    def add(self, f, cup_now, hands):
        for cid, b in cup_now.items():
            self.cups.setdefault(cid, deque(maxlen=200)).append((f, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        for pid, hs in hands.items():
            for side, hx, hy, r in hs:
                self.hands.setdefault((pid, side), deque(maxlen=200)).append((f, hx, hy))
    def moves(self, f, cid, hand_key, cup_h):
        """-> (cup displacement in cup heights, follow score 0-1) over the last hold_window_s."""
        win = RULES["hold_window_s"] * self.fps
        def disp(q):
            if not q:
                return None
            old = next((e for e in q if e[0] >= f - win), None)
            return None if old is None or old[0] == q[-1][0] else (q[-1][1] - old[1], q[-1][2] - old[2])
        dc, dh = disp(self.cups.get(cid)), disp(self.hands.get(hand_key))
        if dc is None:
            return 0.0, 0.0
        mc = math.hypot(*dc) / cup_h
        if dh is None or mc < 1e-6:
            return mc, 0.0
        diff = math.hypot(dc[0] - dh[0], dc[1] - dh[1]) / cup_h
        return mc, max(0.0, 1.0 - diff / mc)

def mouth_point(kpts, conf, kpt_conf=0.3):
    """Approximate mouth from COCO pose: nose pushed a bit away from the eyes."""
    if kpts is None or conf[0] < kpt_conf:
        return None
    nose = kpts[0]
    eyes = [kpts[i] for i in (1, 2) if conf[i] >= kpt_conf]
    if not eyes:
        return float(nose[0]), float(nose[1])
    em = np.mean(eyes, 0)
    return float(nose[0] + 0.4 * (nose[0] - em[0])), float(nose[1] + 0.4 * (nose[1] - em[1]))

def find_pairs(cup_now, hands):
    """Hand->cup pairs close enough to examine: [(cid, pid, side, hx, hy, r)]."""
    out = []
    for pid, hs in hands.items():
        for side, hx, hy, r in hs:
            for cid, b in cup_now.items():
                if circle_box_gap(hx, hy, r, b) <= RULES["gate"] * max(1.0, b[3] - b[1]):
                    out.append((cid, pid, side, hx, hy, r))
    return out

def analyse(frame, cup_now, people, hands, kpts_of, seg, motion=None, f=0, pad=0.3):
    """Segment every hand / cup / person involved in a close hand->cup pair (one SAM call on a crop around them),
    then measure each pair. Returns None if no pair, else a dict:
      objects: [(kind, key, box_in_frame)], feats (N,256), masks (N,h,w) in crop pixels, crop (x1,y1,x2,y2),
      pairs: [{cid, pid, side, hand_i, cup_i, geo (N_GEO,), rule}]"""
    pairs = find_pairs(cup_now, hands)
    if not pairs:
        return None
    H, W = frame.shape[:2]
    objs, idx = [], {}
    def add(kind, key, box, pt, lab):
        if (kind, key) not in idx:
            idx[(kind, key)] = len(objs); objs.append([kind, key, list(map(float, box)), pt, lab])
    for cid, pid, side, hx, hy, r in pairs:
        b = cup_now[cid]
        add("cup", cid, b, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), 1)
    for cid, pid, side, hx, hy, r in pairs:
        hb = [hx - r, hy - r, hx + r, hy + r]
        near = min((cc for cc, pp, ss, *_ in pairs if (pp, ss) == (pid, side)),
                   key=lambda cc: circle_box_gap(hx, hy, r, cup_now[cc]))
        cb = cup_now[near]; ccx, ccy = (cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2
        inside = hb[0] <= ccx <= hb[2] and hb[1] <= ccy <= hb[3]
        add("hand", (pid, side), hb, (ccx, ccy) if inside else (hx, hy), 0 if inside else 1)   # "not the cup" point
    for cid, pid, *_ in pairs:
        if pid in people:
            pb = people[pid]
            add("person", pid, pb, ((pb[0] + pb[2]) / 2, pb[1] + 0.3 * (pb[3] - pb[1])), 1)
    # crop around hands + cups (people are only context, they may stick out of the crop)
    hc = np.array([o[2] for o in objs if o[0] != "person"])
    x1, y1, x2, y2 = hc[:, 0].min(), hc[:, 1].min(), hc[:, 2].max(), hc[:, 3].max()
    p = pad * max(x2 - x1, y2 - y1, 64)
    x1, y1 = int(max(0, x1 - p)), int(max(0, y1 - p)); x2, y2 = int(min(W, x2 + p)), int(min(H, y2 + p))
    crop = np.ascontiguousarray(frame[y1:y2, x1:x2])
    cw, ch = x2 - x1, y2 - y1
    boxes = [[min(max(b[0] - x1, 0), cw - 1), min(max(b[1] - y1, 0), ch - 1), min(max(b[2] - x1, 1), cw), min(max(b[3] - y1, 1), ch)]
             for _, _, b, _, _ in objs]
    pts = [[min(max(pt[0] - x1, 0), cw - 1), min(max(pt[1] - y1, 0), ch - 1)] for *_, pt, _ in objs]
    masks, feats = seg(crop, boxes, pts, [o[4] for o in objs])
    out = []
    for cid, pid, side, hx, hy, r in pairs:
        hi, ci = idx[("hand", (pid, side))], idx[("cup", cid)]
        kp = kpts_of.get(pid)
        mouth = mouth_point(*kp) if kp is not None else None
        mv = motion.moves(f, cid, (pid, side), max(1.0, cup_now[cid][3] - cup_now[cid][1])) if motion else None
        geo = pair_geometry(masks[hi], masks[ci], (hx - x1, hy - y1, r), [v - o for v, o in zip(cup_now[cid], (x1, y1, x1, y1))],
                            None if mouth is None else (mouth[0] - x1, mouth[1] - y1), mv)
        out.append({"cid": cid, "pid": pid, "side": side, "hand_i": hi, "cup_i": ci, "geo": geo, "rule": rule_relation(geo)})
    return {"objects": [(o[0], o[1], o[2]) for o in objs], "kinds": np.array([KINDS[o[0]] for o in objs]),
            "feats": feats, "masks": masks, "crop": (x1, y1, x2, y2), "pairs": out}

def cup_axis_coords(cm, xs, ys):
    """The cup's own frame, from a rotated rectangle fitted to its mask: the rim line joins the two top corners,
    the perpendicular through the centre is the cup's "up". Returns, for points (xs, ys): u = distance above the rim line
    along that axis, v = sideways distance from the rim's middle, plus half the rim width and the cup height (pixels).
    With an upright camera and glass this is the same as "above the top of the mask"; it also works when either is tilted."""
    cys, cxs = np.nonzero(cm)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.column_stack([cxs, cys]).astype(np.float32))
    a = np.deg2rad(ang)
    d1, d2 = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])   # directions of the rect's two sides
    up, (along, across) = (d1, (rw, rh)) if abs(d1[1]) >= abs(d2[1]) else (d2, (rh, rw))  # cup axis = side closest to vertical
    if up[1] > 0:
        up = -up                                             # image y grows downwards: "up" points to smaller y
    side = np.array([-up[1], up[0]])
    rim_c = np.array([cx, cy]) + up * along / 2              # middle of the rim line (between the two top corners)
    px, py = xs - rim_c[0], ys - rim_c[1]
    return px * up[0] + py * up[1], px * side[0] + py * side[1], across / 2, max(1.0, along)

def pair_geometry(hm, cm, hand, cup_box, mouth, motion):
    """Measurements of one hand->cup pair, all in cup heights (crop pixel coordinates in, numbers out)."""
    hx, hy, r = hand
    x1, y1, x2, y2 = cup_box
    h, w = max(1.0, y2 - y1), max(1.0, x2 - x1)
    ccx, ccy = (x1 + x2) / 2, (y1 + y2) / 2
    mask_ok = float(hm.any() and cm.any())
    contact = over = area = 0.0
    if mask_ok:
        k = max(1, int(round(RULES["touch_dilate"] * h)))
        dil = cv2.dilate(hm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
        contact = float((dil & cm).sum() / max(1, cm.sum()))
        ys, xs = np.nonzero(hm)
        u, v, half_w, ch = cup_axis_coords(cm, xs, ys)       # hand pixels in the cup's own frame (u = up from the rim line)
        above = (np.abs(v) <= half_w) & (u >= -0.1 * ch) & (u <= RULES["over_range"] * ch)
        over = float(above.mean()) if u.mean() > -0.1 * ch else 0.0
        area = float(hm.sum() / max(1, cm.sum()))
    mouth_d = 5.0 if mouth is None else min(5.0, point_box_gap(mouth[0], mouth[1], cup_box) / h)
    move, follow = motion if motion is not None else (0.0, 0.0)
    return np.array([(hx - ccx) / h, (hy - ccy) / h, r / h, w / h, circle_box_gap(hx, hy, r, cup_box) / h, contact, over,
                     min(area, 10.0), min(move, 5.0), follow, mouth_d, float(motion is not None), mask_ok], np.float32)

def rule_relation(geo):
    """Hand-written relation from the measurements (priority: drinking > holding > over > touching > none)."""
    g = dict(zip(GEO_NAMES, geo))
    touching = g["contact"] >= RULES["touch_min"]
    if touching and g["mouth_dist"] <= RULES["drink_dist"]:
        return "drinking"
    if touching and g["cup_move"] >= RULES["hold_move"] and g["follow"] >= RULES["hold_follow"]:
        return "holding"
    if g["over_frac"] >= RULES["over_min"]:
        return "over"
    return "touching" if touching else "none"

class RelationHead(nn.Module):
    """Relate-Anything-style relation head, small enough to train on a few thousand pairs:
    object tokens (SAM feature + kind) -> transformer encoder (objects in the same frame attend to each other)
    -> subject (hand) / object (cup) projections -> one score per relation (bilinear, as in RAM)
    + a small MLP on the pair's mask geometry."""
    def __init__(self, n_cls=len(REL_CLASSES), d_feat=256, d=128, layers=2, use_feats=True, use_geo=True, drop=0.2):
        super().__init__()
        self.n_cls, self.dk, self.use_feats, self.use_geo = n_cls, 32, use_feats, use_geo
        self.inp = nn.Sequential(nn.Linear(d_feat + 3, d), nn.LayerNorm(d), nn.Dropout(drop))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, drop, batch_first=True), layers,
                                         enable_nested_tensor=False)
        self.sub, self.obj = nn.Linear(d, n_cls * self.dk), nn.Linear(d, n_cls * self.dk)
        self.geo = nn.Sequential(nn.Linear(N_GEO, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, n_cls))
        self.bias = nn.Parameter(torch.zeros(n_cls))
        self.register_buffer("geo_mean", torch.zeros(N_GEO)); self.register_buffer("geo_std", torch.ones(N_GEO))   # set from training data
    def forward(self, feats, kinds, pad, pb, pi, pj, geo):
        """feats (B,N,256), kinds (B,N), pad (B,N) True=padding, pairs given as batch/subject/object index vectors, geo (P,N_GEO)."""
        out = self.bias.expand(len(pb), -1)
        if self.use_feats:
            x = torch.cat([F.normalize(feats, dim=-1), F.one_hot(kinds, 3).float()], -1)
            x = self.enc(self.inp(x), src_key_padding_mask=pad)
            s = self.sub(x[pb, pi]).view(-1, self.n_cls, self.dk)
            o = self.obj(x[pb, pj]).view(-1, self.n_cls, self.dk)
            out = out + (s * o).sum(-1) / self.dk ** 0.5
        if self.use_geo:
            out = out + self.geo(((geo - self.geo_mean) / self.geo_std).clamp(-5, 5))   # clamp: unseen ranges cannot blow up
        return out

def load_head(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = RelationHead(**ck["config"]).to(device).eval()
    m.load_state_dict(ck["state_dict"])
    assert ck["classes"] == REL_CLASSES, ck["classes"]
    return m, ck

@torch.no_grad()
def head_predict(model, A, device="cpu"):
    """Relation probabilities (P, n_cls) for the pairs of one analyse() result."""
    feats = torch.as_tensor(A["feats"], dtype=torch.float32, device=device)[None]
    kinds = torch.as_tensor(A["kinds"], dtype=torch.long, device=device)[None]
    pad = torch.zeros(kinds.shape, dtype=torch.bool, device=device)
    P = len(A["pairs"])
    pi = torch.as_tensor([p["hand_i"] for p in A["pairs"]], device=device)
    pj = torch.as_tensor([p["cup_i"] for p in A["pairs"]], device=device)
    geo = torch.as_tensor(np.stack([p["geo"] for p in A["pairs"]]), device=device)
    return model(feats, kinds, pad, torch.zeros(P, dtype=torch.long, device=device), pi, pj, geo).softmax(-1).cpu().numpy()

def draw_pair(frame, A, pair, title, max_side=480):
    """Picture of one hand->cup pair: hand mask red, cup mask blue, the pose-based hand circle in yellow (where the hand
    should be, even if SAM's mask missed it), zoomed on the pair. Used for label review and alert snapshots."""
    x1, y1, x2, y2 = A["crop"]
    img = frame[y1:y2, x1:x2].copy()
    for i, c in ((pair["hand_i"], (40, 40, 255)), (pair["cup_i"], (255, 90, 40))):
        m = A["masks"][i]
        img[m] = (0.55 * img[m] + 0.45 * np.array(c)).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, c, 2)
    hb = np.array(A["objects"][pair["hand_i"]][2]) - [x1, y1, x1, y1]
    cb = np.array(A["objects"][pair["cup_i"]][2]) - [x1, y1, x1, y1]
    cv2.circle(img, (int((hb[0] + hb[2]) / 2), int((hb[1] + hb[3]) / 2)), int((hb[2] - hb[0]) / 2), (0, 230, 255), 2)
    u = [min(hb[0], cb[0]), min(hb[1], cb[1]), max(hb[2], cb[2]), max(hb[3], cb[3])]
    p = max(1.2 * (cb[3] - cb[1]), 30)
    zx1, zy1 = int(max(0, u[0] - p)), int(max(0, u[1] - p))
    zx2, zy2 = int(min(img.shape[1], u[2] + p)), int(min(img.shape[0], u[3] + p))
    img = img[zy1:zy2, zx1:zx2]
    s = max_side / max(img.shape[:2])
    img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
    bar = np.full((28, max(img.shape[1], 10), 3), 255, np.uint8)
    cv2.putText(bar, title, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return np.vstack([bar, img])
