"""Build relate_cups_hands_v2.ipynb from relate_cups_hands.ipynb (v1 stays untouched).

v2 adds hand-written constraints, no training:
  1. WHERE the hand touches the cup: rim/top, body, base/stem (bands along the cup's own axis). Only rim touches count.
  2. HOVER vs PASSING: a hand over the opening counts only when it is slow (hovering); a fast hand is "passing over",
     and the notebook says where it went next (a face, another cup).
  3. The ORDER of what happened: hover / rim touch -> quick withdrawal -> hand back to own body, plus context
     (owner out of view / turned away, drink changed afterwards). Each cue adds points.
  4. LEVELS instead of yes/no: info / watch / possible spiking, always with a plain description.
  5. A "stranger" who appears right after the owner left view is treated as the owner back with a new number.
The v1 rules ("rules", "learned", "distance") still run alongside, so the comparison table shows v1 vs v2.

usage: python build_relate_v2_notebook.py <v1.ipynb> <out_v2.ipynb>
"""
import json, sys, copy

src, dst = sys.argv[1], sys.argv[2]
nb = json.load(open(src))
cells = nb["cells"]
S = lambda i: "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(True)
    if cells[i]["cell_type"] == "code":
        cells[i]["outputs"], cells[i]["execution_count"] = [], None


def rep(text, old, new, count=1):
    assert text.count(old) == count, (old[:80], text.count(old))
    return text.replace(old, new)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)}


# ---------------------------------------------------------------- 0. title
t = S(0)
t = rep(t, "# Drink Guardian: who is doing what to which drink (tracking + relation model)",
        "# Drink Guardian v2: who is doing what to which drink, with touch-location and sequence constraints\n\n"
        "**What is new in v2** (the v1 notebook is unchanged; v1's rules still run here for comparison):\n\n"
        "1. **Where the hand touches the cup**: the cup's SAM mask is split into three bands along the cup's own axis "
        "(rim / top, body, base / stem). A touch low on the glass (moving it, pushing it, holding it by the stem) is "
        "described but never raises the level. Only a touch **at the rim** counts.\n"
        "2. **Hovering vs passing over**: a hand over the opening counts only when it is slow (`HOVER_MAX_SPEED`). "
        "A fast hand is *passing over*, and the summary says where it went next (someone's face, another cup).\n"
        "3. **What happened, in order**: hover / rim touch, then a quick withdrawal, then the hand back to the body; "
        "plus context (the owner out of view or turned away, the drink changed afterwards). Each cue adds points (`POINTS`).\n"
        "4. **Levels instead of yes / no**: every incident is described in words and gets a level: **info**, **watch** "
        "or **possible spiking** (`LEVELS`). Nothing is called spiking from one cue alone.\n"
        "5. **Owner back with a new number**: a \"stranger\" who appears just after the owner left view is treated as the owner.\n\n"
        "The thresholds are first guesses set on three staged clips: check them on more clips, especially harmless ones.\n\n"
        "---\n\n# (v1 description) Drink Guardian: who is doing what to which drink (tracking + relation model)")
put(0, t)

# ---------------------------------------------------------------- 1. settings
s = S(2)
s = rep(s, "SAVE_TO_DRIVE = True", "SAVE_TO_DRIVE = False          # True: also copy the results zip to Google Drive")
s = rep(s, 'ALERT_MODE        = "rules"', 'ALERT_MODE        = "v2"   ')
s = rep(s, 'GROUND_TRUTH = {\n    # "my_staged_clip": [(12.0, 15.5), (40.0, 43.0)],\n}',
        'GROUND_TRUTH = {"staged_A_66s": [(55, 58.5)], "staged_B_13s": [(3.5, 6.2)], "staged_C_48s": [(35, 41)]}\n'
        '# format: "my_staged_clip": [(12.0, 15.5), (40.0, 43.0)]   (a video not listed here is not scored)')
s += '''

# ---------------- v2 constraints: where and how the hand acts, in order (hand-written, nothing to train) ----------------
USE_V2 = True
# 1. where the hand touches the cup, along the cup's own axis (fractions of the cup's height, measured from the rim line)
ZONE_TOP  = 0.30        # contact within this far below the rim = "at the rim / top"
ZONE_BASE = 0.30        # contact within this far above the bottom = "at the base / stem"; in between = "body"
# 2. hovering vs passing over (hand speed in cup heights per second, from the pose hand circle)
HOVER_MAX_SPEED   = 1.5     # over the opening and slower than this = HOVERING; faster = passing over
HOVER_MIN_SECONDS = 0.5     # hovering at least this long earns the "hover" points
RIM_MIN_SECONDS   = 0.4     # touching at the rim at least this long earns the "rim touch" points
DEST_SECONDS      = 1.0     # after passing over: the hand reaching a face or another cup within this time = "on the way to ..."
# 3. what happens after
WITHDRAW_SECONDS  = 0.6     # look this long after the hover / rim touch ...
WITHDRAW_SPEED    = 2.5     # ... a hand faster than this = pulled back quickly
BODY_SECONDS      = 2.0     # hand back at the person's own hip / pocket within this time
OWNER_AWAY_FRAC   = 0.5     # owner out of view / face hidden / head turned away for at least this share of the hover
# points per cue and the levels they lead to (an incident's level = the highest-scoring non-owner)
POINTS = {"hover": 2, "rim touch": 1, "quick withdrawal": 1, "owner away": 1, "hand to own body": 1, "drink changed": 2}
LEVELS = [(4, "possible spiking"), (2, "watch"), (0, "info")]   # (minimum points, level), highest first
'''
put(2, s)

# ---------------------------------------------------------------- 2. install cell: keep Drive only if asked (already guarded)

# ---------------------------------------------------------------- 3. v2 core (new cell after the relation core)
V2_CORE = r'''# ===== v2 constraints: contact zone, hand speed, hover vs passing, cue points =====
HARMLESS = ("pushing", "low touch", "held low", "passing")           # described, never an alert in v2
V2_WORDS = {"over": "held a hand over the opening of cup{c}", "passing": "passed a hand quickly over cup{c}",
            "rim touch": "touched cup{c} at the rim", "drinking": "had cup{c} at their face",
            "low touch": "touched cup{c} low on the glass (body / base)", "held low": "held cup{c} low on the glass (body / base)",
            "pushing": "slid cup{c} along the table (moving it)"}

def contact_zone(hm, cm, cup_h):
    """Where the hand touches the cup: share of contact pixels in the rim/top, body and base/stem bands of the cup's
    own axis (the rim line from the rotated rectangle fitted to the SAM cup mask). -> (zone, {band: share})"""
    if not (hm.any() and cm.any()):
        return "none", {}
    k = max(1, int(round(RULES["touch_dilate"] * cup_h)))
    dil = cv2.dilate(hm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    ys, xs = np.nonzero(dil & cm)
    if len(xs) < max(3, RULES["touch_min"] * cm.sum()):
        return "none", {}
    u, v, half_w, ch = cup_axis_coords(cm, xs, ys)                  # u = up from the rim line (negative = below the rim)
    top, base = u >= -ZONE_TOP * ch, u <= -(1 - ZONE_BASE) * ch
    share = {"top": float(top.mean()), "base": float(base.mean()), "body": float((~top & ~base).mean())}
    return max(share, key=share.get), share

_analyse_v1 = analyse
def analyse(frame, cup_now, people, hands, kpts_of, seg, motion=None, f=0, pad=0.3):
    """v1 analyse + where each hand touches its cup (pair["zone"], pair["zone_share"])."""
    A = _analyse_v1(frame, cup_now, people, hands, kpts_of, seg, motion, f, pad)
    if A is not None:
        for pr in A["pairs"]:
            b = A["objects"][pr["cup_i"]][2]
            pr["zone"], pr["zone_share"] = contact_zone(A["masks"][pr["hand_i"]], A["masks"][pr["cup_i"]], max(1.0, b[3] - b[1]))
    return A

def track_speed(track, f0, f1, cup_h, fps, min_dt=0.15):
    """Largest hand speed (cup heights / s) between frames f0 and f1, from points at least min_dt apart."""
    pts = [p for p in track if f0 <= p[0] <= f1]
    best, j = 0.0, 0
    for i in range(len(pts)):
        while j < i and (pts[i][0] - pts[j + 1][0]) / fps >= min_dt:
            j += 1
        if (pts[i][0] - pts[j][0]) / fps >= min_dt:
            best = max(best, math.dist(pts[i][1:3], pts[j][1:3]) / ((pts[i][0] - pts[j][0]) / fps) / cup_h)
    return best

def hand_speed_now(track, f, cup_h, fps, window=0.3):
    """Hand speed over the last `window` seconds (start to end displacement), cup heights / s."""
    pts = [p for p in track if f - window * fps <= p[0] <= f]
    if len(pts) < 2 or pts[-1][0] - pts[0][0] < 0.1 * fps:
        return 0.0
    return math.dist(pts[-1][1:3], pts[0][1:3]) / ((pts[-1][0] - pts[0][0]) / fps) / cup_h

def v2_relation(pr, pushed, speed):
    """v1 rule relation + where the hand touches + how fast it moves."""
    r, z = pr["rule"], pr.get("zone", "none")
    if pushed and r in ("holding", "touching"):
        return "pushing"
    if r == "over":
        return "over" if speed <= HOVER_MAX_SPEED else "passing"
    if r in ("touching", "holding"):
        return "rim touch" if z == "top" else ("held low" if r == "holding" else "low touch")
    return r                                                            # drinking / none

if USE_RELATIONS and USE_V2 and "v2" not in METHODS:
    METHODS.insert(1, "v2")
    MODES = ["distance"] + METHODS
if ALERT_MODE not in MODES:
    ALERT_MODE = MODES[-1]
print("alert rules:", MODES, "| drawn on the video:", ALERT_MODE)

# ---- after-the-fact cues, from what was logged every frame ----
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_HIP, R_HIP = 0, 1, 2, 3, 4, 11, 12

def owner_away(ctx, owner_ids, cid, frames):
    """Share of `frames` where the owner is out of view, their face is hidden, or their head is turned away from the cup
    (rough: from where the nose is compared with the visible ear)."""
    if not frames or not owner_ids:
        return 0.0
    away = 0
    for f in frames:
        kp = next((ctx["kp"][f][o] for o in owner_ids if o in ctx["kp"].get(f, {})), None)
        box = ctx["cups"].get(f, {}).get(cid)
        if kp is None:
            away += 1; continue
        k, c = kp
        if c[NOSE] < KPT_CONF and c[L_EYE] < KPT_CONF and c[R_EYE] < KPT_CONF:
            away += 1; continue                                     # back of the head to the camera
        ears = [k[i] for i in (L_EAR, R_EAR) if c[i] >= KPT_CONF]
        if box is not None and c[NOSE] >= KPT_CONF and len(ears) == 1:   # profile: the face points away from the visible ear
            facing = np.sign(k[NOSE][0] - ears[0][0])
            to_cup = np.sign((box[0] + box[2]) / 2 - k[NOSE][0])
            if facing != 0 and to_cup != 0 and facing != to_cup:
                away += 1
    return away / len(frames)

def where_hand_went(ctx, pid, side, f_end, cid, fps):
    """Within DEST_SECONDS after f_end: the first face (nose) or other cup the hand reaches, as words, or ''."""
    for fr, hx, hy, r in ctx["hands"].get((pid, side), []):
        if fr <= f_end or fr > f_end + DEST_SECONDS * fps:
            continue
        for q, (k, c) in ctx["kp"].get(fr, {}).items():
            if c[NOSE] >= KPT_CONF and math.dist((hx, hy), k[NOSE]) <= 1.5 * r:
                return "their own face" if q == pid else f"P{q}'s face"
        for c2, b in ctx["cups"].get(fr, {}).items():
            if c2 != cid and circle_box_distance(hx, hy, r, b) <= 0:
                return f"cup{c2}"
    return ""

def hand_to_own_body(ctx, pid, side, f_end, fps):
    """The wrist comes back to the person's own hip / pocket area within BODY_SECONDS (needs the hips to be visible)."""
    w = L_WRIST if side == "L" else R_WRIST
    n = 0
    for fr in range(f_end + 1, f_end + int(BODY_SECONDS * fps) + 1):
        kp = ctx["kp"].get(fr, {}).get(pid)
        if kp is None:
            continue
        k, c = kp
        if c[w] < KPT_CONF or c[L_HIP] < KPT_CONF or c[R_HIP] < KPT_CONF:
            continue
        hip_w = max(10.0, math.dist(k[L_HIP], k[R_HIP]))
        if math.dist(k[w], (k[L_HIP] + k[R_HIP]) / 2) <= 0.8 * hip_w:
            n += 1
    return n >= 3

def describe_incident_v2(inc, rel_rows, checks, fps, ctx):
    """Plain description of the incident window + cue points + level (info / watch / possible spiking)."""
    a, b, cid, owner = inc["start"], inc["end"], inc["cup_id"], inc["owner_id"]
    alias = set(inc.get("maybe_owner", []))                            # probably the owner back with a new number
    owners = {owner} | alias if owner is not None else set()
    who = lambda p: f"P{p}" + (" (owner)" if p == owner else " (probably the owner, new number)" if p in alias
                               else " (not the owner)" if owner is not None else "")
    rows = [r for r in rel_rows if r["cup_id"] == cid and a <= r["frame"] <= b and "v2" in r]
    step = max(1, round(REL_EVERY_SECONDS * fps))
    lines = [f"{inc['trigger'] / fps:.1f} s: " + ", ".join(who(p) for p in inc["people"]) + f" came within reach of cup{cid}"]
    best = {"points": 0, "cues": {}, "person": None, "span": None}
    for p in sorted({r["person_id"] for r in rows} | set(inc["people"]), key=lambda p: (p in owners, p)):
        R = sorted((r for r in rows if r["person_id"] == p), key=lambda r: r["frame"])
        lab = {}
        for r in R:                                                     # strongest label per frame (two hands)
            lab[r["frame"]] = min(lab.get(r["frame"], "none"), r["v2"], key=lambda x: V2_PRIORITY.index(x))
        frames_of = lambda *ls: sorted(fr for fr, l in lab.items() if l in ls)
        def span_txt(fr):
            runs = 1 + sum(1 for x, y in zip(fr, fr[1:]) if y - x > fps)
            return (f"{runs}x, " if runs > 1 else "") + f"about {len(fr) * step / fps:.1f} s ({fr[0] / fps:.1f}-{fr[-1] / fps:.1f} s)"
        acts = []
        for l in ("over", "rim touch", "drinking", "passing", "held low", "low touch", "pushing"):
            fr = frames_of(l)
            if not fr:
                continue
            txt = V2_WORDS[l].format(c=cid) + " " + span_txt(fr)
            if l == "passing":
                side = next(r["hand"] for r in reversed(R) if r["frame"] == fr[-1])
                dest = where_hand_went(ctx, p, side, fr[-1], cid, fps)
                txt += f" on the way to {dest}" if dest else ""
            if l in ("held low", "low touch", "pushing"):
                txt += " - harmless"
            acts.append(txt)
        if acts:
            lines.append(f"{who(p)}: " + "; ".join(acts))
        elif p in inc["people"]:
            lines.append(f"{who(p)}: hand near cup{cid} but did not touch it or go over it")
        if p in owners or owner is None:
            continue
        # ---- cue points for a non-owner ----
        cues = {}
        hov, rim = frames_of("over"), frames_of("rim touch", "drinking")
        if len(hov) * step / fps >= HOVER_MIN_SECONDS:
            cues["hover"] = POINTS["hover"]
        if len(rim) * step / fps >= RIM_MIN_SECONDS:
            cues["rim touch"] = POINTS["rim touch"]
        key = sorted(set(hov) | set(rim))
        if cues:
            f_end = key[-1]
            side = next(r["hand"] for r in reversed(R) if r["frame"] == f_end)
            h = max(1.0, ctx["cups"].get(f_end, {}).get(cid, [0, 0, 0, 1])[3] - ctx["cups"].get(f_end, {}).get(cid, [0, 0, 0, 1])[1])
            if track_speed(ctx["hands"].get((p, side), []), f_end, f_end + WITHDRAW_SECONDS * fps, h, fps) >= WITHDRAW_SPEED:
                cues["quick withdrawal"] = POINTS["quick withdrawal"]
            span_frames = [fr for fr in range(key[0], key[-1] + 1) if fr in ctx["kp"]]
            if owner_away(ctx, owners, cid, span_frames) >= OWNER_AWAY_FRAC:
                cues["owner away"] = POINTS["owner away"]
            if hand_to_own_body(ctx, p, side, f_end, fps):
                cues["hand to own body"] = POINTS["hand to own body"]
        ch = [c for c in checks if c["cup_id"] == cid and f"P{p}" in str(c["people"]).split()
              and c["end_s"] >= a / fps and c["start_s"] <= b / fps]
        if any(c["changed"] is True for c in ch):
            cues["drink changed"] = POINTS["drink changed"]
        pts = sum(cues.values())
        if pts > best["points"] or best["person"] is None:
            sp = (key[0] / fps, key[-1] / fps) if key else (inc["trigger"] / fps, inc["last_near"] / fps)
            best = {"points": pts, "cues": cues, "person": p, "span": sp}
    for c in [c for c in checks if c["cup_id"] == cid and c["end_s"] >= a / fps and c["start_s"] <= b / fps]:
        if c["change_score"] == "":
            lines.append(f"drink: not checked ({c['note']})")
        elif c["comparable"] is not True:
            lines.append("drink: the cup was moved, so before and after can't be compared")
        else:
            lines.append("drink: " + ("CHANGED after the visit" if c["changed"] else "no visible change") + f" (score {c['change_score']})")
    for p in alias:
        lines.append(f"P{p} first appeared just after the owner P{owner} went out of view: treated as the owner back with a new number")
    level = next(name for need, name in LEVELS if best["points"] >= need)
    why = ", ".join(f"{k} +{v}" for k, v in best["cues"].items())
    verdict = f"{level.upper()}" + (f" (P{best['person']}: {best['points']} points: {why})" if best["cues"] else "")
    sp = best["span"] or (inc["trigger"] / fps, inc["last_near"] / fps)
    return {"level": level, "points": best["points"], "cues": why, "suspect": "" if best["person"] is None else f"P{best['person']}",
            "act_start_s": round(sp[0], 2), "act_end_s": round(sp[1], 2), "description": " | ".join(lines), "v2_verdict": verdict}
'''

# ---------------------------------------------------------------- 4. process(): log what v2 needs, v2 relation, v2 alerts, v2 summaries
p = S(10)
p = rep(p, 'PRIORITY = ["drinking", "holding", "over", "pushing", "touching", "none"]   # how several hands of one person are summarised\n'
           'CONTACT = ("touching", "holding", "drinking", "pushing")',
        'PRIORITY = ["drinking", "holding", "over", "rim touch", "pushing", "held low", "touching", "low touch", "passing", "none"]   # how several hands of one person are summarised\n'
        'V2_PRIORITY = PRIORITY\n'
        'CONTACT = ("touching", "holding", "drinking", "pushing", "rim touch", "low touch", "held low")')
p = rep(p, "    rows, f = [], -1\n", "    rows, f = [], -1\n    ctx = {\"hands\": {}, \"kp\": {}, \"cups\": {}}                          # v2: per-frame log for the after-the-fact cues\n")
p = rep(p, "        for cid, box in cup_now.items():\n            cup_hist.setdefault(cid, deque(maxlen=max(2, round(1.5 * fps / PROCESS_EVERY)))).append((f, list(box)))\n",
        "        for cid, box in cup_now.items():\n            cup_hist.setdefault(cid, deque(maxlen=max(2, round(1.5 * fps / PROCESS_EVERY)))).append((f, list(box)))\n"
        "        for pid, hs in hands.items():                                   # v2 log\n"
        "            for side, hx, hy, r in hs:\n"
        "                ctx[\"hands\"].setdefault((pid, side), []).append((f, hx, hy, r))\n"
        "        ctx[\"kp\"][f] = {pid: (np.asarray(k)[:, :2].copy(), np.asarray(c).copy()) for pid, (k, c) in kpts_of.items()}\n"
        "        ctx[\"cups\"][f] = {cid: list(b) for cid, b in cup_now.items()}\n")
p = rep(p, '                rel = {"rules": (push(pr["rule"]), 1.0)}\n',
        '                rel = {"rules": (push(pr["rule"]), 1.0)}\n'
        '                ch_ = max(1.0, cup_now[pr["cid"]][3] - cup_now[pr["cid"]][1])\n'
        '                spd = hand_speed_now(ctx["hands"].get((pr["pid"], pr["side"]), []), f, ch_, fps)\n'
        '                if "v2" in METHODS:\n'
        '                    rel["v2"] = (v2_relation(pr, pushed, spd), 1.0)\n')
p = rep(p, '"is_owner": "" if owner is None else owner == pr["pid"], "rule": rel["rules"][0],\n',
        '"is_owner": "" if owner is None else owner == pr["pid"], "rule": rel["rules"][0],\n'
        '                                 **({"v2": rel["v2"][0], "zone": pr.get("zone", ""), "hand_speed": round(spd, 2),\n'
        '                                     **{f"zone_{k}": round(v, 2) for k, v in pr.get("zone_share", {}).items()}} if "v2" in rel else {}),\n')
p = rep(p, 'if rel in ("holding", "drinking"):', 'if rel in ("holding", "drinking", "held low"):')
p = rep(p, 'elif st["rel"] in CONTACT and st["rel"] != "pushing" and not (REQUIRE_OWNER_AWAY and owner_on):   # pushing a cup is harmless',
        'elif st["rel"] in CONTACT and st["rel"] not in HARMLESS and not (REQUIRE_OWNER_AWAY and owner_on):   # pushing / low touches are harmless')
p = rep(p, '            msg = "POTENTIAL SPIKING: " + ", ".join(f"P{p} at cup{c}" for c, p in sorted(alerts))',
        '            msg = ("CHECK: " if ALERT_MODE == "v2" else "POTENTIAL SPIKING: ") + ", ".join(f"P{p} at cup{c}" for c, p in sorted(alerts))')
p = rep(p, '    inc_rows = [summarise_incident(inc, rel_rows, checks, throws, all_events, fps) for inc in incidents]\n',
        '    inc_rows = [summarise_incident(inc, rel_rows, checks, throws, all_events, fps) for inc in incidents]\n'
        '    if "v2" in METHODS:                                                    # v2: description + cue points + level\n'
        '        for inc, r in zip(incidents, inc_rows):\n'
        '            r.update(describe_incident_v2(inc, rel_rows, checks, fps, ctx))\n')
p = rep(p, '        fields = ["incident", "cup_id", "owner_id", "people_in_reach", "window_start_s", "trigger_s", "window_end_s", "verdict", "summary",\n                  "clip", "what really happened"]\n        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(inc_rows)',
        '        fields = ["incident", "cup_id", "owner_id", "people_in_reach", "window_start_s", "trigger_s", "window_end_s",\n'
        '                  *(["level", "points", "cues", "suspect", "act_start_s", "act_end_s", "description"] if "v2" in METHODS else []),\n'
        '                  "verdict", "summary", "clip", "what really happened"]\n'
        '        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(inc_rows)')
p = rep(p, '''            fh.write(f"Incident {r['incident']}  ({r['window_start_s']}-{r['window_end_s']} s, clip {r['clip'] or '-'})\\n  " +
                     r["summary"].replace(" | ", "\\n  ") + f"\\n  -> {r['verdict']}\\n\\n")''',
        '''            if "description" in r:
                fh.write(f"Incident {r['incident']}  ({r['window_start_s']}-{r['window_end_s']} s, clip {r['clip'] or '-'})  LEVEL: {r['level']}\\n  " +
                         r["description"].replace(" | ", "\\n  ") + f"\\n  -> {r['v2_verdict']}\\n  (per-frame alert rules: {r['verdict']})\\n\\n")
            else:
                fh.write(f"Incident {r['incident']}  ({r['window_start_s']}-{r['window_end_s']} s, clip {r['clip'] or '-'})\\n  " +
                         r["summary"].replace(" | ", "\\n  ") + f"\\n  -> {r['verdict']}\\n\\n")''')
p = rep(p, '''        print(f"   #{r['incident']} {r['window_start_s']}-{r['window_end_s']} s: {r['summary']}  -> {r['verdict']}")''',
        '''        if "description" in r:
            print(f"   #{r['incident']} {r['window_start_s']}-{r['window_end_s']} s [{r['level'].upper()}]: {r['description']}  -> {r['v2_verdict']}")
        else:
            print(f"   #{r['incident']} {r['window_start_s']}-{r['window_end_s']} s: {r['summary']}  -> {r['verdict']}")''')
put(10, p)

# ---------------------------------------------------------------- 5. evaluation: add v2 levels
e = S(12)
e = rep(e, "if table:\n",
        '''    inc_csv = OUT / f"{stem}_incidents.csv"                  # v2 levels, scored on the span of the suspect's acts
    if inc_csv.exists():
        ic = pd.read_csv(inc_csv)
        if "level" in ic:
            for name, keep in (("v2 level: possible spiking", ["possible spiking"]), ("v2 level: watch or higher", ["watch", "possible spiking"])):
                a = ic[ic["level"].isin(keep)]
                c, miss, fa = score(list(zip(a["act_start_s"], a["act_end_s"])), GROUND_TRUTH[stem], GT_TOLERANCE_S)
                table.append({"video": stem, "rule": name, "staged acts": len(GROUND_TRUTH[stem]), "caught": c, "missed": miss, "false alerts": fa})
if table:
''')
put(12, e)

# ---------------------------------------------------------------- 6. watch cell: show v2 incidents
w = S(16)
w = rep(w, 'print("\\nINCIDENTS (non-owner within reach) and what happened:\\n")', 'print("\\nINCIDENTS (non-owner within reach), what happened, and the v2 level:\\n")')
put(16, w)

new_cells = cells[:7] + [md("## 3b. v2 constraints: where the hand touches, hovering vs passing, cue points and levels"), code(V2_CORE)] + cells[7:]
nb["cells"] = new_cells
nb.setdefault("metadata", {})["accelerator"] = "GPU"
nb["metadata"].setdefault("colab", {})["gpuType"] = "T4"
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(dst, "w"), indent=1, ensure_ascii=False)
print("wrote", dst, len(nb["cells"]), "cells")
