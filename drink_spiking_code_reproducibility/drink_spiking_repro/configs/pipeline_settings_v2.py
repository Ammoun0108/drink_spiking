# Exact settings used for every result in the paper (copy of cell "1. Settings" of notebooks/relate_cups_hands_v2.ipynb).
# The notebook already contains these values; this file is for reference and diffing.

CUP_WEIGHTS  = "best.pt"        # your trained detector (drag into the Files panel). Also searched for in Drive results.
VIDEOS       = []               # empty = every video in /content (any folder) and MyDrive/drink_guardian/videos; or list paths
POSE_WEIGHTS = "yolo11s-pose.pt"  # downloaded automatically; "yolo11m-pose.pt" is more accurate, slower

CUP_CONF     = 0.5              # below ~0.5 the detector picks up red candle holders
CUP_IMGSZ    = 960              # same size you trained with
POSE_CONF    = 0.4
KPT_CONF     = 0.3              # ignore wrists/elbows the pose model isn't sure about

# hand region: a circle of radius HAND_RADIUS forearm-lengths, pushed out from the wrist ALONG the elbow->wrist line
# by HAND_OFFSET. HAND_OFFSET = HAND_RADIUS puts the circle's back edge exactly on the wrist, so it covers the hand.
HAND_RADIUS  = 0.33
HAND_OFFSET  = HAND_RADIUS
FOREARM_HISTORY_LEN = 100       # forearm lengths remembered per person (~2 s of both arms at 25 fps) to keep the circle steady

# "within reach": IMAGE distance (pixels; not centimetres - see notes at the end), measured with DISTANCE_FROM:
# "cup_center": straight-line (Euclidean) distance from the CUP'S CENTRE to the closest point of the hand circle.
# "cup_edge":   old rule, from the closest edge of the cup box to the closest point of the hand circle.
DISTANCE_FROM     = "cup_edge"     # paper setting: hand circle edge -> closest edge of the cup box
NEAR_FROM_CENTER_CUP_HEIGHTS = 0.75   # cup_center: within reach if <= 0.75 cup heights (= half the cup + the old 0.25 margin)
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
SAVE_TO_DRIVE = False          # True: also copy the results zip to Google Drive
DRIVE_OUT     = "/content/drive/MyDrive/drink_guardian_results/tracking"

# ---------------- Relation stage (Relate Anything logic) ----------------
USE_RELATIONS     = True
SAM_WEIGHTS       = "mobile_sam.pt"     # lightest SAM (MobileSAM, ~10 M params). "sam_b.pt" = SAM ViT-B (the learned head was trained on ViT-B features, so "learned" is only fair with sam_b)
RELATION_HEAD     = "relation_head.pt"  # from train_relation_head.ipynb. If not found, the rule-based relations are used
REL_EVERY_SECONDS = 0.2                 # relations are computed at most 5x per second, and only when a hand is within 1 cup height of a cup
REL_HOLD_SECONDS  = 0.5                 # a relation stays valid this long between two computations
REL_MIN_PROB      = 0.5                 # learned head: an acting relation counts only if its probability is at least this
OVER_MIN_SECONDS  = 0.3                 # alert: non-owner hand OVER someone's cup at least this long
TOUCH_MIN_SECONDS = 1.0                 # alert: non-owner touching / holding someone's cup at least this long (while the owner's hand is away)
OWNER_VOTES       = 3                   # ownership votes added when someone is seen holding / drinking a cup in its first seconds
ALERT_MODE        = "v2"                # rule drawn on the video: "distance", "rules" or "learned" (all are saved to the CSV). "rules" until the head has seen tampering clips: on photos it learned holding/drinking but not "over"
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
GROUND_TRUTH = {"staged_A_66s": [(55, 58.5)], "staged_B_13s": [(3.5, 6.2)], "staged_C_48s": [(35, 41)]}
# format: "my_staged_clip": [(12.0, 15.5), (40.0, 43.0)]   (a video not listed here is not scored)
GT_TOLERANCE_S = 1.0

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
