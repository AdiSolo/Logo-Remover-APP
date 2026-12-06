"""
Core rebranding pipeline: detect Encar watermark + plate, AI-inpaint them out,
paste our own logo in both spots.

Detection is color/position adaptive (works across image sizes):
  - watermark: red/orange strokes in the top region of a plain background
  - plate:     largest red blob on the grille (lower half), white text masked

Inpainting uses LaMa (via iopaint) for structure-aware fills, with an OpenCV
fallback that needs no model.
"""
import os
import zlib
import cv2
import numpy as np

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


# --------------------------------------------------------------------------
# Logo handling
# --------------------------------------------------------------------------
def load_logo(path=None):
    """Load the BGRA logo (white+blue on transparent)."""
    path = path or os.path.join(ASSET_DIR, "logo.png")
    logo = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if logo is None:
        raise FileNotFoundError(f"logo not found at {path}")
    if logo.shape[2] == 3:  # add opaque alpha if missing
        logo = cv2.cvtColor(logo, cv2.COLOR_BGR2BGRA)
    return logo


def dark_variant(logo, color=(58, 42, 34, 255)):
    """Recolor the white part to dark navy so it reads on light backgrounds."""
    out = logo.copy()
    b, g, r, a = cv2.split(out)
    whiteish = (b > 150) & (g > 150) & (r > 150) & (a > 0)
    out[whiteish] = color
    return out


def paste(dst, logo, cx, cy, target_w):
    """Alpha-composite `logo` centered at (cx, cy), scaled to `target_w` px wide."""
    h, w = logo.shape[:2]
    scale = target_w / w
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    lg = cv2.resize(logo, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = int(cx - nw / 2), int(cy - nh / 2)
    x1, y1 = x0 + nw, y0 + nh
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(dst.shape[1], x1), min(dst.shape[0], y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    lx0, ly0 = dx0 - x0, dy0 - y0
    roi = dst[dy0:dy1, dx0:dx1]
    sub = lg[ly0:ly0 + roi.shape[0], lx0:lx0 + roi.shape[1]]
    al = (sub[:, :, 3] / 255.0)[..., None]
    dst[dy0:dy1, dx0:dx1] = (sub[:, :, :3] * al + roi * (1 - al)).astype(np.uint8)


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
def _red_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return (((h < 20) | (h > 165)) & (s > 60) & (v > 60)).astype(np.uint8) * 255


# Known "Trust Encar" watermark variants (assets/logos-to-remove/*.png), loaded
# once and matched against dark-background photos where colour detection can't help.
_WM_TMPLS = None


def _wm_templates():
    global _WM_TMPLS
    if _WM_TMPLS is None:
        _WM_TMPLS = []
        d = os.path.join(ASSET_DIR, "logos-to-remove")
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                    t = cv2.imread(os.path.join(d, fn), cv2.IMREAD_GRAYSCALE)
                    if t is not None:
                        _WM_TMPLS.append(t)
    return _WM_TMPLS


def _match_watermark_topright(img, min_score=0.62):
    """Locate the watermark by matching known logo templates in the top-right region.
    Returns a box only on a HIGH-confidence match — low scores mislocalise onto the
    car, so we'd rather skip (leave a faint mark) than risk inpainting the vehicle."""
    tmpls = _wm_templates()
    if not tmpls:
        return None
    H, W = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    x0, y1 = int(0.42 * W), int(0.45 * H)  # watermark always sits in the top-right
    sub = g[0:y1, x0:W]
    best = None
    for t in tmpls:
        th, tw = t.shape
        tf = t.astype(np.float32)
        for s in np.linspace(0.30, 1.20, 16):
            w, h = int(tw * s), int(th * s)
            if w < 40 or h < 20 or w >= sub.shape[1] or h >= sub.shape[0]:
                continue
            r = cv2.matchTemplate(sub, cv2.resize(tf, (w, h)), cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            if best is None or mx > best[0]:
                best = (mx, (loc[0] + x0, loc[1]), w, h)
    if best and best[0] >= min_score:
        _, loc, w, h = best
        return (loc[0], loc[1], loc[0] + w, loc[1] + h)
    return None


# Optional trained detector (assets/wm_detector.pt). Preferred when present; the
# heuristic below is the fallback so the tool works with or without the model.
_WM_MODEL = None


def _wm_model():
    global _WM_MODEL
    if _WM_MODEL is None:
        p = os.path.join(ASSET_DIR, "wm_detector.pt")
        if os.path.exists(p):
            try:
                from ultralytics import YOLO
                _WM_MODEL = YOLO(p)
            except Exception as e:
                print(f"[wm] could not load detector: {e}")
                _WM_MODEL = False
        else:
            _WM_MODEL = False
    return _WM_MODEL


# Confidence floor for the trained detector. The v2 model is precision-first
# (val P≈0.97 @ mAP50 0.99), so 0.40 keeps recall high while not firing on the
# clean/dealer photos that must be left untouched. Tune via env if needed.
WM_ML_CONF = float(os.environ.get("REBRAND_WM_ML_CONF", "0.40"))

# Max half-stroke-width (px) a masked component may have before it's treated as a
# solid car-body intrusion (not watermark text) and dropped. See build_mask.
#
# DO NOT scale this with image width. It looks like a units bug — the gate is an
# absolute pixel count applied to images of any size, and the catalogue sends
# 1160px-wide renders of a 640px original, so the bold "Encar" glyphs exceed
# 12px half-width, get dropped as "car body", coverage collapses and
# _wm_removal_is_partial declines. Measured 2026-12-05, same photos both sizes:
#
#   pair   native 640px             catalogue's 1160px
#   13     coverage 1.000 remove    coverage 0.469 DECLINE
#   15     coverage 0.996 remove    coverage 0.560 DECLINE
#   26     coverage 0.999 remove    coverage 0.185 DECLINE
#   28     coverage 0.990 remove    coverage 0.586 DECLINE
#
# Scaling the gate to 22px at 1160px "fixes" all four — and is WRONG. Running
# pair 13 end-to-end through the live service at 640px, where the gate already
# passes, removes the watermark AND erases the truck: roof, cabin, pillars and
# rear section inpainted away into the studio wall. The watermark there overlaps
# the car, the thresholded glyph is one connected component WITH the roof, and
# no thickness number separates them.
#
# So the decline is not a malfunction, it is the guard working. Re-measured by
# EYE on the same 32 pairs (2026-12-05), 12 carried a real watermark: 7 removed
# cleanly, 1 removed leaving a red smear, 4 declined. Detection recall was 12/12
# at conf 0.566-0.929 against the 0.40 gate, so the detector is NOT the problem
# and a v3 retrain would fix nothing here. The fix is appearance-based glyph/car
# separation — see the note in _wm_removal_is_partial — not a different constant
# here, and not a new model.
WM_MAX_STROKE_HALF = float(os.environ.get("REBRAND_WM_MAX_STROKE_HALF", "12"))


# Low internal floor for the initial detection pass: on hard backgrounds (near-white
# walls, colour-matching gradients) the model often splits ONE watermark into two
# overlapping boxes — a tight high-confidence box around bold "Encar" plus a looser,
# lower-confidence box that also spans the "Trust" script above it. Detecting at a
# low floor lets us see that companion box; WM_ML_CONF still gates whether we act at
# all (see below).
WM_ML_DETECT_FLOOR = float(os.environ.get("REBRAND_WM_ML_DETECT_FLOOR", "0.15"))


def _boxes_overlap(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def _detect_watermark_ml(img, conf=None):
    m = _wm_model()
    if not m:
        return None
    conf = WM_ML_DETECT_FLOOR if conf is None else conf
    try:
        res = m.predict(img, conf=conf, verbose=False)[0]
    except Exception:
        return None
    H, W = img.shape[:2]
    cand = []
    for b in res.boxes:
        if int(b.cls) != 0:  # only the watermark class
            continue
        x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
        # The 'Trust Encar' watermark is ALWAYS top-right and fixed-position. Reject
        # boxes elsewhere (a dealer's own centre/left logo text) so clean dealer photos
        # are never inpainted/smudged — precision matters far more than one extra catch.
        cx = (x0 + x1) / 2
        if cx < 0.45 * W or y0 > 0.40 * H:
            continue
        cand.append((float(b.conf), (x0, y0, x1, y1)))
    if not cand:
        return None
    cand.sort(key=lambda c: -c[0])
    # Require a genuinely confident primary detection (WM_ML_CONF) before acting at
    # all — this is what keeps dealer signage from ever triggering a clean.
    if cand[0][0] < WM_ML_CONF:
        return None
    px0, py0, px1, py1 = cand[0][1]
    uy0, uy1 = py0, py1
    for c, box in cand[1:]:
        # Only extend the VERTICAL range from an overlapping companion box, keep the
        # primary (tighter, higher-confidence) horizontal range as-is. Unioning width
        # too would sweep in extra car surface at the sides on some angles.
        if _boxes_overlap((px0, py0, px1, py1), box):
            x0, y0, x1, y1 = box
            uy0, uy1 = min(uy0, y0), max(uy1, y1)
    return (px0, uy0, px1, uy1)


# Edge-template detector. Matches the "Encar" wordmark by its EDGE structure
# (polarity-independent → works whether the semi-transparent watermark renders
# dark-on-light or light-on-dark), then expands the box up/right to also cover the
# small "Trust" script. This is the primary detector; it is far more reliable across
# Encar's backgrounds than colour/ML, which missed dark-background watermarks.
_WM_EDGE_TMPL = None
# Precision-first cutoff: 0.40 excludes bold dealer signage (e.g. "TOYOTA CERTIFIED"
# ~0.34) while keeping real watermarks (0.40+). ~63% recall; the faint tail is left
# untouched (no harm) rather than risking damage to clean/dealer photos.
WM_EDGE_MIN_SCORE = float(os.environ.get("REBRAND_WM_MIN_SCORE", "0.40"))


def _edges(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.normalize(cv2.magnitude(gx, gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _wm_edge_template():
    """Edge map of the 'Encar' wordmark, cropped from the averaged template asset."""
    global _WM_EDGE_TMPL
    if _WM_EDGE_TMPL is None:
        t = cv2.imread(os.path.join(ASSET_DIR, "wm_template.jpg"), cv2.IMREAD_GRAYSCALE)
        _WM_EDGE_TMPL = _edges(t[35:105, 80:300]) if t is not None else False
    return _WM_EDGE_TMPL


def _detect_watermark_edge(img):
    """(score, full_box) — box covers 'Trust Encar', expanded up/right from the
    'Encar' match. box is None if no template asset or no location found."""
    tmpl = _wm_edge_template()
    if tmpl is False:
        return 0.0, None
    TH, TW = tmpl.shape
    H, W = img.shape[:2]
    ox = int(0.46 * W)
    roi = img[0:int(0.32 * H), ox:W]
    if roi.shape[0] < TH or roi.shape[1] < TW:
        return 0.0, None
    e = _edges(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
    best, bloc, bs = -1.0, None, 1.0
    for s in (0.8, 0.9, 1.0, 1.1, 1.25):
        tw, th = int(TW * s), int(TH * s)
        if e.shape[0] < th or e.shape[1] < tw:
            continue
        r = cv2.matchTemplate(e, cv2.resize(tmpl, (tw, th)), cv2.TM_CCOEFF_NORMED)
        _, mx, _, ml = cv2.minMaxLoc(r)
        if mx > best:
            best, bloc, bs = mx, ml, s
    if bloc is None:
        return best, None
    tw, th = int(TW * bs), int(TH * bs)
    ex0, ey0 = ox + bloc[0], bloc[1]        # 'Encar' top-left in full image
    x0 = int(ex0 - 0.15 * tw); x1 = int(ex0 + tw + 0.45 * tw)
    y0 = int(ey0 - 1.55 * th); y1 = int(ey0 + th + 0.18 * th)
    return best, (max(0, x0), max(0, y0), min(W, x1), min(H, y1))


# Below this local-background brightness a real "Trust Encar" watermark can render
# fully achromatic (grey/white on a dark-ish studio wall) — see
# _watermark_color_consistent. Above it, a real watermark reliably keeps its
# red/orange tint, so the colour check applies. Calibrated on a 100-photo scan of a
# real cleaning batch: achromatic renders clustered at bg<=70 (up to a Hyundai
# Ioniq6 at 69-70), coloured renders started at bg>=152 — a clean gap, so 100 sits
# safely in the middle with margin on both sides.
WM_DARK_BG_MAX = float(os.environ.get("REBRAND_WM_DARK_BG_MAX", "100"))
# Minimum fraction of the kept (text-stroke) pixels that must fall in the red/orange
# hue range on a light background. Same 100-photo scan: every genuine light-bg
# watermark showed >=0.017 (even faint ones); the only exact 0.000 was the known
# false positive (blue/grey "DEUTSCH AUTOWORLD" dealer signage, twice). 0.01 keeps a
# safety margin below the real floor while still requiring more than stray-pixel noise.
WM_MIN_RED_FRAC = float(os.environ.get("REBRAND_WM_MIN_RED_FRAC", "0.01"))


def _watermark_color_consistent(img, box):
    """Final safety net: on a light background, a real 'Trust Encar' watermark's
    strokes are reliably red/orange-tinted. Dealer signage in other colours (e.g.
    "DEUTSCH AUTOWORLD" in blue/grey) can otherwise pass position + shape gating —
    this catches it by colour instead. Skipped on dark backgrounds, where the real
    watermark itself can render achromatic (grey/white), so the check would
    otherwise reject genuine dark-bg detections."""
    x0, y0, x1, y1 = box
    reg = img[y0:y1, x0:x1]
    if reg.size == 0:
        return False
    gray = cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY)
    if int(np.median(gray)) <= WM_DARK_BG_MAX:
        return True
    keepm = _watermark_stroke_mask(gray)
    total = int((keepm > 0).sum())
    if total == 0:
        return False
    red_reg = _red_mask(reg)
    frac = float(((keepm > 0) & (red_reg > 0)).sum()) / total
    return frac >= WM_MIN_RED_FRAC


def detect_watermark_box(img, red):
    """Locate the 'Trust Encar' watermark. UNION of two precision-guarded detectors:
      1. trained YOLO model (assets/wm_detector.pt) — high recall, catches the
         dark-background / faint watermarks the edge matcher missed (~50% recall wall);
      2. edge-template match — the backstop, used when the model doesn't fire.
    The model is tried first; on a miss we fall back to the edge match. Both only
    return a box on a confident detection, so clean/dealer photos stay untouched.
    The legacy colour heuristic runs only if neither the model nor the template ship.
    Every candidate box then passes through _watermark_color_consistent as a final
    cross-check before being accepted."""
    box = None
    ml = _detect_watermark_ml(img)
    if ml is not None:
        box = ml
    elif _wm_edge_template() is not False:
        score, edge_box = _detect_watermark_edge(img)
        box = edge_box if (edge_box is not None and score >= WM_EDGE_MIN_SCORE) else None
    else:
        H, W = img.shape[:2]
        top = red.copy()
        top[int(H * 0.30):, :] = 0
        n, _, st, _ = cv2.connectedComponentsWithStats(top)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 150]
        if keep:
            xs = [st[i, cv2.CC_STAT_LEFT] for i in keep] + [st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] for i in keep]
            ys = [st[i, cv2.CC_STAT_TOP] for i in keep] + [st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] for i in keep]
            pad = 22
            box = (int(max(0, min(xs) - pad)), int(max(0, min(ys) - pad)),
                   int(min(W, max(xs) + pad)), int(min(H, max(ys) + pad)))
        else:
            box = _match_watermark_topright(img)

    if box is not None and not _watermark_color_consistent(img, box):
        return None
    return box


# The red Encar PLACEHOLDER plate, and nothing else that is red. "The largest
# plate-shaped red blob in the lower half" is also a tail-light: of 119 hits on
# 280 photos 22 were not the placeholder — 13 tail-lights, a reflector, a bag, a
# kerb, a steering-wheel button — and each was handed to LaMa and smeared. What
# the placeholder has and they do not, measured on the 97 that were real:
PLATE_MIN_W_FRAC = 0.055        # of the photo's width (real, head-on: 0.066 and up; at an angle 0.056 and up.
                                # Tail-lights that read like the word are 0.049 and under)
PLATE_TOP_CLEAR_PX = 8          # a blob cut by the top of the search area continues above it:
                                # that is a lamp or a body panel (15 of the 22; real ones start 67px lower or more)
PLATE_MIN_RED = 0.50            # a solid rectangle (real: 0.55 and up; lamps are outlines round a dark lens)
PLATE_WHITE = (0.012, 0.20)     # ...with white lettering on it (real: 0.017-0.136 of the box)
PLATE_WHITE_CX = (0.35, 0.70)   # ...centred (real: 0.43-0.63 across, 0.17-0.54 down)
PLATE_WHITE_CY = (0.10, 0.62)

# That rule was measured on one studio's photos of one maker's trucks, and the
# first 68 live photos went outside it: a Baic mini-truck's tail-light is a red
# rectangle with a white reversing lamp in the middle, and three of them were
# erased. A by-model sample of the whole pickup list (576 photos, 23 models)
# then found 13 false hits in 182 — more lamps, the red "GMC" grille badge, a
# Chevrolet bowtie on a red bonnet, rust and a kerb in outdoor shots. "Red with
# something white in the middle" describes all of them. What only the
# placeholder has is the word. So, on top of the above:
PLATE_MAX_ASPECT = 4.6          # real: 1.31-4.32 (two formats, long and US-size); the kerb was 5.2. It stood at
                                # 4.3 on "real: up to 4.00" until a long plate dead ahead measured 4.32, read 0.87
                                # and stayed on the live site through three builds. Anything wider than
                                # PLATE_WIDE_ASPECT needs a plain reading anyway, so the word guards this end
PLATE_MIN_ASPECT = float(os.environ.get("REBRAND_PLATE_MIN_ASPECT", "0.9"))
PLATE_MAX_H_FRAC = float(os.environ.get("REBRAND_PLATE_MAX_H_FRAC", "0.135"))
PLATE_HEADON_ASPECT = 1.3       # the shape and size the placeholder has seen head-on, which is all the
PLATE_HEADON_W_FRAC = 0.06      # first rule was measured on (see PLATE_WORD_ODD)
PLATE_HEADON_H_FRAC = 0.12
PLATE_MAX_HUE_OFF = 10          # median hue of the field, in OpenCV degrees from pure red. Real: 0-6;
                                # _red_mask reaches to 20, which is orange — rust, kerbs and amber lenses sat at 14-17
PLATE_WORD_MIN = 0.45           # the lettering matches the word "Encar" (assets/plate_word.png). Real plates
                                # score 0.45-0.96 (722 of them, 97% above 0.62). Of the things that pass every
                                # other rule here and are not plates, the best reads 0.36
PLATE_WORD_NORM_H = 64          # the box is scaled to this height before the word is looked for
PLATE_WORD_SIZES = (0.24, 0.27, 0.30, 0.34, 0.38, 0.42, 0.47, 0.52, 0.58, 0.64, 0.70, 0.76)
                                # the word's height as a share of the plate's: small on the long plate,
                                # larger where the red mask caught only part of the field
PLATE_WORD_CX = (0.40, 0.62)    # ...and it is in the middle (real: 0.48-0.56 across, 0.46-0.67 down)
PLATE_WORD_CY = (0.38, 0.74)
PLATE_TWIN_AREA = 0.125         # a second red blob of like size at the same height: plates do not come in
PLATE_TWIN_DY = 0.6             # pairs, lamps do
PLATE_TWIN_SIZE = (0.4, 2.5)
PLATE_WORD_SURE = 0.62          # the lettering is plainly "Encar". A weak reading (PLATE_WORD_MIN up to
                                # here) is what a plate seen at an angle gives: a squat box, standing alone.
                                # So a weak reading is refused where it has another explanation:
                                #  - a twin. Yet a plain reading overrides the twin rule: a red tow hook, a
                                #    bumper insert or a red car behind is a twin too, and the rule alone
                                #    turned away 6 real plates (0.68-0.91). Best twinned non-plate: 0.55.
                                #  - a wide box. A plate seen square-on reads clearly (163 of them on unseen
                                #    photos: 0.69 and up); an amber indicator lamp of the same shape read
                                #    0.46 and was taken. Wide things that are not plates: 0.43-0.54.
PLATE_WIDE_ASPECT = 3.0
                                #  - a place no plate hangs. On a red pickup shot from slightly above, the
                                #    door mirror dropped just inside the search area, its cap a red box of
                                #    plate shape (2.5:1) with a highlight across the middle that read 0.47,
                                #    and it was painted out. Of 1,854 plates removed on the live pickup list
                                #    the highest began 0.52 down the photo (weak readings: 0.575); the
                                #    mirror began at 0.464.
                                #  - red all round it. The placeholder hangs on a bumper, which is black or
                                #    chrome even on a red truck: the ring half a plate-height wide round a
                                #    weak-reading plate was at most 0.09 the plate's own red (49 of them).
                                #    Round the mirror cap, sitting in a red door, it was 0.21.
PLATE_WEAK_MIN_TOP = 0.52
PLATE_WEAK_MAX_RED_ROUND = 0.15
# THE WORD DECIDES. Everything above PLATE_MAX_ASPECT was written before the
# word could be read, as stand-ins for it: a share of white, the white's centre,
# the outline a plate has head-on. With the word read they turned away more
# plates than lamps. A scan of all 6,095 live photos of the pickup list found
# about 100 still carrying a placeholder that reads "Encar" plainly, on trucks
# counted logo-free (the count only knows the wordmark):
#  - 42 seen at an angle — the three-quarter front view, the first photo of most
#    listings. The box of a plate turned away from the camera is squarer than
#    1.3:1 (0.93-1.31 here) and narrower than 0.06 of the photo.
#  - about 45 whose lettering is not "white" by the numbers: dim in the dark
#    studio, faded to pink in sunlight, or off-centre in a box widened by the
#    plate's own edge. They read 0.62-0.91.
# So a plain reading (PLATE_WORD_SURE) is taken on the word, the field being
# solid and red and the box not cut by the search area; and only a weak one is
# held to the stand-ins as well. Squarer or smaller than the placeholder is
# head-on, a weak reading has to be this good — the one thing this let in at
# 0.45 was a tail-light reading 0.46, and the plates it costs read 0.43-0.47.
PLATE_WORD_ODD = 0.50
# TURNED TO FACE THE CAMERA. The word is matched the way it is printed, head-on,
# and a plate seen from the side is not that: its letters lean and bunch, and
# plates a person reads at a glance read 0.24-0.59. A scan of the 6,095 live
# pickup photos after v22 found 36 still carrying one, each on a truck counted
# logo-free — nearly all the first, three-quarter photo of a big American pickup
# (RAM, GMC, F-150) shot outdoors, where the US-size placeholder hangs steeply
# turned: a box taller than wide (0.68-0.94 here) and, on eleven, narrower than
# PLATE_MIN_W_FRAC. Pulled square by its own four corners and read again, the 36
# read 0.70-0.88. Of the 2,309 other red panels on photos where nothing is
# taken, the best — tail-lights, every one near the top — reads 0.64, and they
# stand 0.40-0.50 down the photo where these plates begin at 0.54. So a panel
# that reads plainly once straightened is a plate, where a plate hangs
# (PLATE_WEAK_MIN_TOP); and for this reading alone the box may be as squat and
# as small as those were. Found by looking at every panel the reading ranked
# high; the earlier scan had trusted the flat reading to rank them.
PLATE_TURNED_SURE = 0.67
PLATE_TRY_BLOBS = 12             # red blobs tried, largest first. It was six, and in the studio with the orange
                                 # backdrop the wall, the floor and the car behind are six red blobs before the
                                 # plate: two plates reading 0.76 and 0.82 head-on were never looked at (7th, 8th)
PLATE_TURNED_ASPECTS = (1.5, 2.0, 2.6, 3.3, 4.2)   # the straightened panel is tried at each: its true shape is not known
PLATE_TURNED_MIN_W_FRAC = 0.040  # real: 0.041 and up
PLATE_TURNED_MIN_ASPECT = 0.65   # real: 0.68 and up
PLATE_TURNED_MAX_H_FRAC = 0.145  # real: 0.138 and under

# ON RED. Every rule above starts from a red blob, and a blob is only a plate's
# shape when what is round the plate is not red too. On a red truck the plate and
# the bumper are one blob the size of the car; on a bronze one the paint passes for
# red; a plate in shadow is maroon and falls out of the mask in pieces. Found on
# the live photos after v23 by looking for the word itself with no blob asked for
# first: 18 placeholders, most of them head-on, bright and large, on trucks filed
# as clean (ten red Actyon Sports, two bronze, two red Rangers, a red Sierra, a
# Master lit orange by the sun, and three maroon plates on a dark bumper).
#
# So when no blob gives a plate, the word is looked for first — pale lettering
# standing in a red field — and the plate's box is fitted round it: on each side
# the nearest strong edge beyond the lettering, or where the red ends if that
# comes sooner. That box is then read with the same reader as every other plate.
# Measured on the 3,818 originals where no blob gives a plate: the 18 read
# 0.75-0.93 and their boxes are 0.094-0.150 of the photo wide. Of the 493 other
# places the word is sighted at 0.50 or better (tail-lights, badges on red paint,
# a red warning sticker) the best reads 0.65, and only two have a box 0.085 wide,
# reading 0.52 and 0.37. Two of the 493 are real plates turned from the camera
# (0.63 and 0.58, 0.075 and 0.066 wide): below both bars, and left to the brush.
PLATE_ONRED_WORD_MIN = 0.50      # the first, coarse sighting of the word. Real: 0.556 and up
PLATE_ONRED_SURE = 0.70          # the fitted box read by _plate_word_score. Real: 0.754 and up
PLATE_ONRED_MIN_W_FRAC = 0.085   # real: 0.094 and up
PLATE_ONRED_LETTER_H = (9, 11, 13, 15, 18, 21, 25, 29, 34, 40)   # letter heights tried, px

_PLATE_WORD = None


def _plate_word():
    """The word on the placeholder as a 0..1 template, or False if the asset is
    missing — in which case no plate is ever accepted (see detect_plate_box)."""
    global _PLATE_WORD
    if _PLATE_WORD is None:
        t = cv2.imread(os.path.join(ASSET_DIR, "plate_word.png"), cv2.IMREAD_GRAYSCALE)
        _PLATE_WORD = t.astype(np.float32) / 255.0 if t is not None else False
    return _PLATE_WORD


def _plate_word_score(hsv, comp):
    """How well the lettering on a red field matches the word "Encar": the best
    normalised correlation of the template with the field's lettering, over the
    sizes the word comes in and only where the word sits. `hsv` is the box,
    `comp` the red blob inside it.

    Lettering is read two ways and the better one counts: as plain white, and as
    "paler than this plate's own red" — a plate in shadow is maroon with lilac
    letters, which is nowhere near white and scored 0.35 on the first reading
    alone. Only what lies inside the field's own outline counts, so a white
    bumper in the corners of a slanted plate's box is not lettering."""
    T = _plate_word()
    if T is False or not comp.any():
        return -1.0
    h, w = comp.shape
    hull = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(comp.astype(np.uint8))), 1)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    sm, vm = float(np.median(sat[comp])), float(np.median(val[comp]))
    readings = (
        np.clip((val - 150) / 60, 0, 1) * np.clip((90 - sat) / 60, 0, 1) * hull,
        np.clip((sm - sat) / (0.55 * sm + 1e-6), 0, 1) * np.clip((val - 0.80 * vm) / (0.20 * vm + 1e-6), 0, 1) * hull,
    )
    f = PLATE_WORD_NORM_H / h
    best = -1.0
    for m in readings:
        m = cv2.resize(m.astype(np.float32), (max(8, int(round(w * f))), PLATE_WORD_NORM_H),
                       interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        mh, mw = m.shape
        for frac in PLATE_WORD_SIZES:
            th = int(round(frac * PLATE_WORD_NORM_H))
            tw = int(round(T.shape[1] * th / T.shape[0]))
            if tw >= mw or th >= mh or tw < 8:
                continue
            res = cv2.matchTemplate(m, cv2.resize(T, (tw, th), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
            # The same guard as _wm_best_match, for the same reason: over a
            # window with nothing in it the score is 0/0, and which way that
            # falls depends on the CPU.
            res[~np.isfinite(res) | (_wm_window_var(m, tw, th) < WM_REG_MIN_WINDOW_VAR)] = -1.0
            cx = (np.arange(res.shape[1]) + tw / 2) / mw
            cy = (np.arange(res.shape[0]) + th / 2) / mh
            res[:, (cx < PLATE_WORD_CX[0]) | (cx > PLATE_WORD_CX[1])] = -1.0
            res[(cy < PLATE_WORD_CY[0]) | (cy > PLATE_WORD_CY[1]), :] = -1.0
            best = max(best, float(res.max()))
    return best


def _plate_word_turned(img, blob):
    """The same reading with the panel first pulled square. `blob` is the red
    blob in the whole photo. Its outline is taken down to four corners (or, when
    it will not come down to four, to the tightest slanted rectangle round it),
    the four are mapped to a head-on rectangle at each shape the placeholder
    comes in, and the best reading counts (see PLATE_TURNED_SURE)."""
    cs, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return -1.0
    c = max(cs, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    per = cv2.arcLength(hull, True)
    q = None
    for eps in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10):
        a = cv2.approxPolyDP(hull, eps * per, True)
        if len(a) == 4:
            q = a.reshape(4, 2).astype(np.float32)
            break
    if q is None:
        q = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    q = q[np.argsort(q[:, 1], kind="stable")]
    t, b = q[:2], q[2:]
    t, b = t[np.argsort(t[:, 0], kind="stable")], b[np.argsort(b[:, 0], kind="stable")]
    src = np.array([t[0], t[1], b[1], b[0]], np.float32)
    if cv2.contourArea(src) < 100:
        return -1.0                  # four points in a line: nothing to pull square
    mask = blob.astype(np.uint8) * 255
    best = -1.0
    for asp in PLATE_TURNED_ASPECTS:
        tw, th = int(PLATE_WORD_NORM_H * asp), PLATE_WORD_NORM_H
        M = cv2.getPerspectiveTransform(src, np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], np.float32))
        comp = cv2.warpPerspective(mask, M, (tw, th), flags=cv2.INTER_NEAREST) > 0
        if not comp.any():
            continue
        flat = cv2.warpPerspective(img, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        best = max(best, _plate_word_score(cv2.cvtColor(flat, cv2.COLOR_BGR2HSV), comp))
    return best


def _plate_has_twin(st, n, i):
    """True when another red blob of similar size sits at the same height as
    blob i — the other lamp of a pair, the next letter of a badge."""
    x, y, w, h = (int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP]),
                  int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT]))
    for j in range(1, n):
        if j == i:
            continue
        xx, yy, ww, hh, aa = (int(v) for v in st[j])
        if abs(xx - x) < w * 0.5 and abs(yy - y) < h * 0.5:
            continue                                  # a splinter of the same blob
        if aa < PLATE_TWIN_AREA * w * h:
            continue
        if (abs((yy + hh / 2) - (y + h / 2)) < PLATE_TWIN_DY * h
                and PLATE_TWIN_SIZE[0] <= ww / w <= PLATE_TWIN_SIZE[1]
                and PLATE_TWIN_SIZE[0] <= hh / h <= PLATE_TWIN_SIZE[1]):
            return True
    return False


def _plate_red_round(hsv, red, x, y, w, h):
    """Share of the ring half a plate-height wide round the box that is the
    plate's own kind of red (the mask's red, within PLATE_MAX_HUE_OFF of pure:
    an orange studio wall is not it)."""
    H, W = red.shape[:2]
    pad = max(2, int(round(h * 0.5)))
    y0, y1, x0, x1 = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
    hue = hsv[y0:y1, x0:x1, 0].astype(np.int32)
    same = (red[y0:y1, x0:x1] > 0) & (np.minimum(hue, 180 - hue) <= PLATE_MAX_HUE_OFF)
    inner = same[y - y0:y - y0 + h, x - x0:x - x0 + w]
    return float(int(same.sum()) - int(inner.sum())) / max(1, same.size - inner.size)


def _plate_redish(hsv):
    """Red as a field of colour, darker and duller than _red_mask asks: a plate in
    shadow is maroon (value 45-60) and must still count as one field."""
    hue = hsv[:, :, 0].astype(np.int32)
    return (np.minimum(hue, 180 - hue) <= PLATE_MAX_HUE_OFF) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 45)


def _plate_word_in_red(hsv, top):
    """Where the word stands in a red field below `top`, with no shape asked of the
    field: (score, x, y, tw, th), the box of the lettering in photo coordinates,
    or a score of -1. A coarse sighting only — see _plate_on_red."""
    T = _plate_word()
    none = (-1.0, 0, 0, 0, 0)
    if T is False:
        return none
    redish = _plate_redish(hsv[top:]).astype(np.uint8)
    field = cv2.morphologyEx(redish, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 9)))
    field = cv2.morphologyEx(field, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 13)))  # a field, not a line
    if int(field.sum()) < 400:
        return none
    ys, xs = np.nonzero(field)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    field = field[y0:y1, x0:x1]
    letters = ((field > 0) & (redish[y0:y1, x0:x1] == 0) & (hsv[top + y0:top + y1, x0:x1, 1] < 150)).astype(np.float32)
    best = none
    for th in PLATE_ONRED_LETTER_H:
        tw = int(round(T.shape[1] * th / T.shape[0]))
        if tw >= letters.shape[1] or th >= letters.shape[0]:
            continue
        res = cv2.matchTemplate(letters, cv2.resize(T, (tw, th), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
        # The guard of _plate_word_score, for its reason: a window of plain field
        # has no lettering in it, its score is 0/0, and that falls either way.
        res[~np.isfinite(res) | (_wm_window_var(letters, tw, th) < WM_REG_MIN_WINDOW_VAR)] = -1.0
        # only where the lettering lies inside the field
        inside = cv2.boxFilter(field.astype(np.float32), -1, (tw, th), normalize=True, anchor=(0, 0))
        res[inside[:res.shape[0], :res.shape[1]] < 0.85] = -1.0
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (float(mx), int(loc[0]) + x0, int(loc[1]) + y0 + top, tw, th)
    return best


def _plate_box_round_word(img, hsv, x, y, tw, th):
    """The plate's box, fitted round its lettering: on each side the nearest strong
    edge beyond the letters, or the place the red ends if that comes sooner (a
    maroon plate on a black bumper has next to no edge; a red plate on a red
    bumper has no end to the red). Searched only as far as a plate's margins go."""
    H, W = img.shape[:2]
    f = img.astype(np.float32)
    gx = np.abs(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)).max(axis=2)
    gy = np.abs(cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)).max(axis=2)
    redish = _plate_redish(hsv)
    r0, r1 = max(0, int(y - 0.1 * th)), min(H, int(y + 1.1 * th))
    c0, c1 = max(0, x), min(W, x + tw)
    ex, ey = gx[r0:r1].mean(axis=0), gy[:, c0:c1].mean(axis=1)
    rx, ry = redish[r0:r1].mean(axis=0), redish[:, c0:c1].mean(axis=1)

    def side(edge, red, start, stop, step):
        idx = [i for i in range(int(start), int(stop), step) if 0 <= i < len(edge)]
        if not idx:
            return int(np.clip(start, 0, len(edge) - 1))
        e = np.array([edge[i] for i in idx])
        at = int(np.argmax(e >= 0.6 * float(e.max())))
        out = np.array([red[i] for i in idx]) < 0.5
        if out.any():
            at = min(at, int(np.argmax(out)))
        return idx[at]

    xl = side(ex, rx, x - 0.12 * tw, x - 1.15 * tw, -1)
    xr = side(ex, rx, x + 1.12 * tw, x + 2.15 * tw, 1)
    yt = side(ey, ry, y - 0.25 * th, y - 1.5 * th, -1)
    yb = side(ey, ry, y + 1.25 * th, y + 2.5 * th, 1)
    return int(xl), int(yt), int(xr - xl), int(yb - yt)


def _plate_on_red(img, top, seen=None):
    """A placeholder plate no red blob can give (PLATE_ONRED_*), or None. `seen`,
    if given, is filled with what was measured — for audits, never for the answer."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, x, y, tw, th = _plate_word_in_red(hsv, top)
    if seen is not None:
        seen.update(hunt=round(s, 3))
    if s < PLATE_ONRED_WORD_MIN:
        return None
    bx, by, bw, bh = _plate_box_round_word(img, hsv, x, y, tw, th)
    if bw < 8 or bh < 8:
        return None
    comp = _plate_redish(hsv[by:by + bh, bx:bx + bw])
    word = _plate_word_score(hsv[by:by + bh, bx:bx + bw], comp) if comp.any() else -1.0
    if seen is not None:
        seen.update(word=[x, y, tw, th], box=[bx, by, bw, bh], soft=round(float(word), 3))
    if (word < PLATE_ONRED_SURE or bw < PLATE_ONRED_MIN_W_FRAC * W or bw > 0.28 * W
            or bh > PLATE_TURNED_MAX_H_FRAC * H or not PLATE_MIN_ASPECT <= bw / bh <= PLATE_MAX_ASPECT):
        return None
    return (bx, by, bw, bh)


def detect_plate_box(img, red):
    """The red Encar placeholder plate in the lower half, or None. Blobs are
    tried largest first, so a tail-light bigger than the plate does not hide it.
    Size/aspect constrained so a red car panel is never mistaken for a plate
    (otherwise inpainting would carve into the vehicle)."""
    H, W = img.shape[:2]
    top = int(H * 0.45)
    low = red.copy()
    low[:top, :] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(low)
    hsv = None
    for i in sorted(range(1, n), key=lambda j: -int(st[j, cv2.CC_STAT_AREA]))[:PLATE_TRY_BLOBS]:
        if st[i, cv2.CC_STAT_AREA] < 500:
            break
        x, y, w, h = (int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP]),
                      int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT]))
        # A plate is small and wide. Reject car-panel-sized/shaped blobs so we never
        # inpaint into the vehicle (e.g. a red-bodied car fills the lower half).
        shaped = (PLATE_MIN_W_FRAC * W <= w <= 0.28 * W and 0.02 * H <= h <= PLATE_MAX_H_FRAC * H
                  and PLATE_MIN_ASPECT <= w / max(h, 1) <= PLATE_MAX_ASPECT)
        # The box a plate turned well away from the camera has, low in the photo:
        # judged only by the reading with the panel pulled square (PLATE_TURNED_SURE).
        turned = (PLATE_TURNED_MIN_W_FRAC * W <= w <= 0.28 * W and 0.02 * H <= h <= PLATE_TURNED_MAX_H_FRAC * H
                  and PLATE_TURNED_MIN_ASPECT <= w / max(h, 1) <= PLATE_MAX_ASPECT and y >= PLATE_WEAK_MIN_TOP * H)
        if not (shaped or turned):
            continue
        if y - top < PLATE_TOP_CLEAR_PX:
            continue
        comp = lab[y:y + h, x:x + w] == i
        if float((red[y:y + h, x:x + w] > 0).mean()) < PLATE_MIN_RED:
            # A plate turned away from the camera is a slanted panel, and a
            # slanted panel leaves the corners of its own box empty: five of the
            # 36 (PLATE_TURNED_SURE) were 0.48-0.50 of their box and solid red.
            # For that reading the panel is measured inside its own outline.
            shaped = False
            hull = cv2.contourArea(cv2.convexHull(cv2.findNonZero(comp.astype(np.uint8))))
            if not turned or float(comp.sum()) < PLATE_MIN_RED * hull:
                continue
        if hsv is None:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # Red, not orange; and it says "Encar".
        hue = hsv[y:y + h, x:x + w, 0][comp].astype(np.int32)
        if float(np.median(np.minimum(hue, 180 - hue))) > PLATE_MAX_HUE_OFF:
            continue
        word = _plate_word_score(hsv[y:y + h, x:x + w], comp) if shaped else -1.0
        if word < PLATE_WORD_SURE and turned and _plate_word_turned(img, lab == i) >= PLATE_TURNED_SURE:
            return (x, y, w, h)
        if word < PLATE_WORD_MIN:
            continue
        if word < PLATE_WORD_SURE:
            # A weak reading has to look the part in every other way: white
            # lettering, centred; the shape the placeholder has head-on; alone,
            # low in the photo, on something that is not red itself.
            white = (hsv[y:y + h, x:x + w, 2] > 170) & (hsv[y:y + h, x:x + w, 1] < 70)
            if not (PLATE_WHITE[0] <= float(white.mean()) <= PLATE_WHITE[1]):
                continue
            ys, xs = np.where(white)
            if not (PLATE_WHITE_CX[0] <= float(xs.mean()) / w <= PLATE_WHITE_CX[1]
                    and PLATE_WHITE_CY[0] <= float(ys.mean()) / h <= PLATE_WHITE_CY[1]):
                continue
            odd = w / max(h, 1) < PLATE_HEADON_ASPECT or w < PLATE_HEADON_W_FRAC * W or h > PLATE_HEADON_H_FRAC * H
            if odd and word < PLATE_WORD_ODD:
                continue
            if (w / max(h, 1) > PLATE_WIDE_ASPECT or _plate_has_twin(st, n, i)
                    or y < PLATE_WEAK_MIN_TOP * H
                    or _plate_red_round(hsv, red, x, y, w, h) > PLATE_WEAK_MAX_RED_ROUND):
                continue
        return (x, y, w, h)
    return _plate_on_red(img, top)


# Fraction of the watermark box (from the top) treated as "text territory" — the
# bold "Encar" + script "Trust" always live here, and a bold, large rendering of
# the wordmark can have strokes several px thicker than a car body's edge sliver at
# small scale, so a single global thickness gate can't tell them apart reliably.
# Below this fraction is the "danger zone", the strip nearest the box's bottom edge
# where a car roof/body actually can intrude. A component is only judged by the
# strict WM_MAX_STROKE_HALF gate if it REACHES the danger zone (its bounding box
# extends into that strip) — checked on the whole box's connectivity, not on the
# zone in isolation (an earlier version sliced the image into two zones before
# finding components, which silently split one physical car-edge intrusion into a
# gated bottom fragment and an UNGATED top fragment — that ungated sliver survived
# and LaMa smeared it into a streak; see the Fiat 500 convertible-roof incident).
WM_TEXT_ZONE_FRAC = float(os.environ.get("REBRAND_WM_TEXT_ZONE_FRAC", "0.80"))


def _local_background(gray):
    """Spatially-varying background estimate, rather than one scalar median — a
    studio gradient wall shifts brightness across the crop, so text sitting on the
    lighter side can be closer to the GLOBAL median than to its own surroundings
    and dodge a single-threshold diff test entirely (seen: "Encar" partly skipped,
    un-inpainted, on an orange-to-pink gradient background). A large median blur
    washes out letter-sized strokes while still tracking the gradient's slower
    variation. Measured on 17 live pickup photos: partial erases fell from 35% to
    27% on this change alone."""
    RH, RW = gray.shape[:2]
    k = min(RH, RW) // 3
    k = k if k % 2 == 1 else k + 1
    k = max(15, min(k, 61))
    if k >= RH or k >= RW:
        k = max(3, (min(RH, RW) - 1) | 1)
    return cv2.medianBlur(gray, k)


def _wm_text_pixels(reg_gray):
    """Pixels in the crop that differ from their local background — the watermark
    strokes, plus whatever car edges share the box. Factored out so the coverage
    guard below measures against exactly the same pixels the mask is built from."""
    bg_map = _local_background(reg_gray)
    return (np.abs(reg_gray.astype(np.int16) - bg_map.astype(np.int16)) > 22).astype(np.uint8) * 255


# A watermark removal is only worth doing if it removes MOST of the wordmark.
# Below this fraction the photo is left alone entirely — see _wm_removal_is_partial.
WM_MIN_TEXT_COVERAGE = float(os.environ.get("REBRAND_WM_MIN_COVERAGE", "0.80"))

# The wordmark lives in the upper part of the box; the lower part is where the car
# intrudes. Coverage is judged on that upper band only, so unremoved car edges
# lower down neither flatter nor condemn the score.
WM_COVERAGE_BAND_FRAC = float(os.environ.get("REBRAND_WM_COVERAGE_BAND", "0.45"))


def _wm_removal_is_partial(reg_gray, keepm):
    """True when the mask would erase only SOME of the detected wordmark.

    This is the difference between a clean result and a botched-looking one. The
    guard that drops thick components is correct — a car edge must never be
    inpainted — but it is all-or-nothing per component, and when a glyph is fused
    to the car (the roll bar and roof of a pickup routinely touch the "Encar"
    stroke) the whole blob is discarded and half the wordmark survives. Measured
    on live pickup photos, 35% of detections came out as a visible half-erase
    like "Enca" sitting beside a smoothed patch.

    A fully watermarked photo reads as an ordinary listing picture; a half-erased
    one reads as a bad edit. So where the removal would be partial we decline it
    and leave the photo untouched — the same fail-safe stance the faint-watermark
    tail already takes. Separating glyph from car properly needs a detector that
    understands appearance, not another geometric rule: per-pixel thinness,
    erode-label-reconstruct and a background-brightness constraint were all tried
    and each traded the wordmark for the roof line, the pillars or the mirror."""
    RH = reg_gray.shape[0]
    band = slice(0, max(4, int(RH * WM_COVERAGE_BAND_FRAC)))
    txt = _wm_text_pixels(reg_gray)[band] > 0
    total = int(txt.sum())
    if total == 0:
        return False  # nothing detected in the text band; nothing to half-erase
    kept = int((txt & (keepm[band] > 0)).sum())
    return (kept / total) < WM_MIN_TEXT_COVERAGE


# --------------------------------------------------------------------------
# Registered wordmark template
# --------------------------------------------------------------------------
# The "Trust Encar" wordmark is one fixed design. Only its tint changes (red and
# orange on a light wall, white on a dark one) and its size, with the render. So
# the mask does not have to be guessed from pixels: slide the design over the
# photo, find where it sits, and inpaint exactly that shape.
#
# Everything this replaces asked a weaker question — "which pixels in the box
# differ from the wall" — which is true of the glyphs AND of every car edge
# sharing the box. On a pickup the roof line routinely runs through "Encar", the
# two become one connected component, and a per-component rule can only take
# both or neither. Measured by eye on 32 before/after pairs (2026-12-05), 12 of
# them carrying a wordmark:
#
#   - 4 were declined outright (glyph fused to the roof, coverage guard tripped)
#   - most of the 8 "removed" had visibly DAMAGED cars: a rear pillar smeared to
#     a black blob, a whole cab turned to grey haze, roofs and glass blurred —
#     thin car features inside the box had been masked along with the text
#
# A registered template has neither failure — once one more fact is respected:
#
# THE WORDMARK IS A SIGN ON THE STUDIO WALL, BEHIND THE CAR. It is not stamped
# over the photo. A pickup's roof cuts off the feet of "Encar"; a white pillar can
# hide "En" outright. So the design tells us where the wordmark COULD be, and the
# photo decides how much of it is showing. Masking the whole placed design — the
# first version of this — inpaints the hidden letter parts too, which are plain
# car with nothing on them, and LaMa rebuilds an undamaged roofline as a row of
# dark blotches. The mask is therefore the design intersected with where its tint
# is actually present (_wm_registered_mask).
#
# Being a physical object it is also seen from slightly different angles, and
# "Trust" drifts a few pixels against "Encar" from studio to studio. The two are
# placed together and then nudged separately (_wm_refine_parts).
#
# It also VERIFIES the detection. The detector's known weakness is firing on a
# dealer's own signage (bold text, top right) and smudging a clean photo. A
# dealer logo is not this shape. On that sample:
#
#     real wordmarks   0.669 - 0.838   (n=12, red and white variants)
#     anything else    0.298 - 0.530   (n=20, incl. dealer wall signs)
#
# so a photo is only touched when the match clears WM_REG_MIN_SCORE. Below it the
# wordmark region is left alone — the same fail-safe stance as before, but now
# decided by "is this actually the wordmark" rather than by a coverage ratio.
_WM_GLYPH = None

# Minimum normalised correlation between the design and the photo. See above.
WM_REG_MIN_SCORE = float(os.environ.get("REBRAND_WM_REG_MIN_SCORE", "0.60"))

# ...and the second way in, for a sign the car is standing in front of.
#
# The plain score counts every hidden letter as a miss, so a tall pickup that
# covers half of "Encar" scores like something that is not the wordmark at all.
# On 280 real pickup photos (2026-12-05) the 0.60 rule alone turned away 30 of
# 164 detected signs, and looking at them, nearly every one was a genuine sign,
# correctly placed, with a roof across it.
#
# The occlusion-aware score (_wm_occlusion_score) asks the fairer question: over
# the pixels that are wall or tint — i.e. NOT car — does the photo match the
# design? Same sample, labelled by eye:
#
#                                        signs the     signs it      not a sign
#                                        detector saw  did not see   (incl. dealer walls)
#     score >= 0.60                        134 / 164      7 / 40        0 / 72
#     ... or mscore >= 0.60, visible       154 / 164     17 / 40        0 / 72
#         >= 0.25, score >= 0.40
#
# Highest scores among the 72 non-signs: 0.55 plain, 0.52 occlusion-aware.
WM_REG_MIN_MSCORE = float(os.environ.get("REBRAND_WM_REG_MIN_MSCORE", "0.60"))
WM_REG_MIN_VISIBLE = float(os.environ.get("REBRAND_WM_REG_MIN_VISIBLE", "0.25"))
WM_REG_SCORE_FLOOR = float(os.environ.get("REBRAND_WM_REG_SCORE_FLOOR", "0.40"))

# Where the sign hangs, as fractions of the frame (x0, y0, x1, y1), for photos the
# detector says nothing about. It misses about one sign in five on pickups —
# mostly the ones a cab hides half of — and the registration needs no detector to
# recognise the design, only somewhere to look. Set REBRAND_WM_REG_SCAN=0 to go
# back to acting on detections only.
WM_REG_SCAN = ((0.56, 0.00, 0.88, 0.40), (0.60, 0.15, 0.85, 0.45))
WM_REG_SCAN_ON = os.environ.get("REBRAND_WM_REG_SCAN", "1") != "0"

# Wordmark width as a fraction of image width. Observed 0.182 and 0.205-0.209
# across three studios; the range is deliberately wider than that.
WM_REG_MIN_FRAC = float(os.environ.get("REBRAND_WM_REG_MIN_FRAC", "0.15"))
WM_REG_MAX_FRAC = float(os.environ.get("REBRAND_WM_REG_MAX_FRAC", "0.30"))


def _wm_glyph():
    """Binary mask of the design (assets/wm_glyph_mask.png), or False if absent —
    in which case build_mask falls back to the legacy stroke heuristic."""
    global _WM_GLYPH
    if _WM_GLYPH is None:
        t = cv2.imread(os.path.join(ASSET_DIR, "wm_glyph_mask.png"), cv2.IMREAD_GRAYSCALE)
        _WM_GLYPH = (t > 127).astype(np.uint8) * 255 if t is not None else False
    return _WM_GLYPH


_WM_GLYPH_PARTS = None


def _wm_glyph_parts():
    """The design split into its two independently-drifting pieces — the "Trust"
    script with its underline, and the bold "Encar" — each a full-size mask."""
    global _WM_GLYPH_PARTS
    if _WM_GLYPH_PARTS is None:
        g = _wm_glyph()
        nn, lab, stt, cen = cv2.connectedComponentsWithStats(g)
        trust = np.zeros_like(g)
        encar = np.zeros_like(g)
        for i in range(1, nn):
            # "Trust" is everything whose centre sits in the top third.
            (trust if cen[i][1] < 0.36 * g.shape[0] else encar)[lab == i] = 255
        _WM_GLYPH_PARTS = [m for m in (trust, encar) if m.any()]
    return _WM_GLYPH_PARTS


def _wm_likelihood_maps(reg_bgr, img_w=1160):
    """Per-pixel "could be wordmark" maps, one per tint the design is rendered in.

    chroma: how much WARMER than the wall a pixel is — redder and yellower, on
            the a/b axes only. Direction matters. This used to be plain distance
            from the region's typical colour, which is true of the red sign and
            just as true of a black cab against a cream wall or a blue one
            against a grey wall; whole roofs then counted as "tinted", sat inside
            the design's footprint, and were handed to the inpainter as sign.
            Only red, orange and their kin are warm: paint in those colours is
            the exception, handled where the pieces are told apart.
    bright: lighter than its surroundings AND thin — a white top-hat, sized to
            pass a stroke and nothing wider — for the white-on-dark variant. It
            used to be "lighter than the local median", and next to a white
            pickup the local median IS the pickup: the letters standing on its
            roof read as background and were left behind, while the roof itself
            read as tint. A top-hat keeps the letter that rises out of the roof
            and drops the roof.

    Both are saturated to 0..1. Unsaturated, the strong red of "Encar" outweighs
    the weaker orange of "Trust" and the match stops caring whether "Trust" is
    there at all; that alone moved the worst real score from 0.609 to 0.669."""
    lab = cv2.cvtColor(reg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    # The wall's colour: the commonest one in the lighter half of the region. A
    # median would do on an empty wall and is dragged off by a car that fills
    # half the frame; the peak of the histogram is not.
    sel = L >= np.percentile(L, 50)
    hist = cv2.calcHist([a[sel].reshape(-1, 1), b[sel].reshape(-1, 1)], [0, 1], None, [96, 96], [80, 176, 80, 176])
    hist = cv2.GaussianBlur(hist, (0, 0), 1.5)
    ia, ib = np.unravel_index(int(np.argmax(hist)), hist.shape)
    wall_a, wall_b = 80.5 + ia, 80.5 + ib
    warm = 0.8 * (a - wall_a) + 0.6 * (b - wall_b)
    # Wider than the fattest stroke at the largest scale searched (~1.6% of the
    # image width), narrower than anything that is a car.
    k = max(15, int(round(0.03 * img_w))) | 1
    # JPEG rings every bright letter with a line of pixels darker than the wall
    # (L 6-14 against a wall of 26). Left in, that line IS the local minimum, so
    # the whole wall around the sign reads 20 levels "brighter than background"
    # and the letters, the gaps between them and the car below fuse into one
    # tinted mass. Close those hairlines first; then take the top-hat.
    base = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    base = cv2.morphologyEx(base, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bright = np.clip(L - base, 0, None)
    return {"chroma": np.clip(warm / 22.0, 0, 1), "bright": np.clip(bright / 35.0, 0, 1)}, L


# A window of the map with nothing in it has no correlation with anything: the
# normalised score there is 0/0. OpenCV settles that by comparing two rounding
# errors, and which way they fall depends on the CPU — on the laptop this was
# measured on, 0; on the server, 1.0, a "perfect match" on a blank wall. Three of
# the first 28 photos cleaned in production were "matched" that way, one of them
# on a brake lamp. A real sign fills its window with ink: variance 0.05 and up.
WM_REG_MIN_WINDOW_VAR = 0.004


def _wm_window_var(lik, tw, th):
    """Variance of `lik` under every tw x th window, laid out like matchTemplate's result."""
    a = lik.astype(np.float64)
    kw = dict(ksize=(tw, th), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_REPLICATE)
    m1 = cv2.boxFilter(a, cv2.CV_64F, **kw)
    m2 = cv2.boxFilter(a * a, cv2.CV_64F, **kw)
    return (m2 - m1 * m1)[:lik.shape[0] - th + 1, :lik.shape[1] - tw + 1]


def _wm_best_match(lik, glyph, scales, box, rx0, ry0):
    """Best (score, x, y, w, h) of the design over `lik` at the given scales, in
    full-image coordinates. A candidate must overlap the detector's box: the
    detector is what says a wordmark is here at all, and without this the match
    is free to wander onto whatever else in the region correlates."""
    x0, y0, x1, y1 = box
    gh, gw = glyph.shape[:2]
    best = None
    for s in scales:
        tw, th = int(round(gw * s)), int(round(gh * s))
        if tw < 40 or tw >= lik.shape[1] or th >= lik.shape[0]:
            continue
        t = cv2.resize(glyph, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        res = cv2.matchTemplate(lik, t, cv2.TM_CCOEFF_NORMED)
        res[~np.isfinite(res) | (_wm_window_var(lik, tw, th) < WM_REG_MIN_WINDOW_VAR)] = -1.0
        _, score, _, loc = cv2.minMaxLoc(res)
        if score <= -1.0:
            continue                                    # nothing in the region but bare wall
        px, py = rx0 + loc[0], ry0 + loc[1]
        ix = max(0, min(px + tw, x1) - max(px, x0))
        iy = max(0, min(py + th, y1) - max(py, y0))
        if ix * iy < 0.25 * min(tw * th, (x1 - x0) * (y1 - y0)):
            continue
        if best is None or score > best[0]:
            best = (float(score), px, py, tw, th)
    return best


def _wm_register_in(img, box, glyph):
    """Best placement of the design around one box, or None."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box
    gh, gw = glyph.shape[:2]
    smin, smax = WM_REG_MIN_FRAC * W / gw, WM_REG_MAX_FRAC * W / gw
    mw, mh = int(gw * smax), int(gh * smax)
    rx0, ry0 = max(0, x0 - mw), max(0, y0 - mh)
    rx1, ry1 = min(W, x1 + mw), min(H, y1 + mh)
    out = None
    maps, lightness = _wm_likelihood_maps(img[ry0:ry1, rx0:rx1], W)
    for tint, lik in maps.items():
        coarse = _wm_best_match(lik, glyph, np.geomspace(smin, smax, 16), box, rx0, ry0)
        if coarse is None:
            continue
        fine = coarse
        if coarse[0] >= 0.30:      # refining moves a score by a few hundredths, not from here to 0.40
            # The coarse grid steps ~4.7%; a stroke is ~5% of the wordmark's width, so
            # a one-step scale error is a whole stroke of misalignment at the far end.
            s0 = coarse[3] / gw
            fine = _wm_best_match(lik, glyph, s0 * np.linspace(0.94, 1.06, 13), box, rx0, ry0) or coarse
        if out is None or fine[0] > out["score"]:
            out = {"score": fine[0], "tint": tint, "x": fine[1], "y": fine[2], "w": fine[3], "h": fine[4],
                   "lik": lik, "L": lightness, "origin": (rx0, ry0), "size": (rx1 - rx0, ry1 - ry0),
                   "frame": (W, H)}
    return out


def register_wordmark(img, box=None):
    """Locate the design near the detector's box — or, with no box, where the
    sign usually hangs (WM_REG_SCAN).

    Returns the best placement — "score", "mscore", "visible", "tint",
    "x"/"y"/"w"/"h" in image coordinates, plus what the removal needs — or None
    if the design asset is missing or nothing could be placed. wordmark_accepted()
    says whether it is good enough to act on.

    The detector's box is a HINT, not the answer: it reliably marks that a
    wordmark is present but not where its edges are. On 2 of 12 it covered only
    "car" and left "Trust" and "En" outside, which is why masking inside the box
    produced a half-erased wordmark even once the car was excluded."""
    glyph = _wm_glyph()
    if glyph is False:
        return None
    H, W = img.shape[:2]
    if box:
        boxes = [tuple(int(v) for v in box)]
    elif WM_REG_SCAN_ON:
        boxes = [(int(a * W), int(b * H), int(c * W), int(d * H)) for a, b, c, d in WM_REG_SCAN]
    else:
        return None
    out = None
    for bx in boxes:
        r = _wm_register_in(img, bx, glyph)
        if r is not None and (out is None or r["score"] > out["score"]):
            out = r
    if out is not None:
        out["hinted"] = bool(box)
        out["placed"], out["parts"] = _wm_refine_parts(out)
        out["mscore"], out["visible"] = _wm_occlusion_score(out)
    return out


def wordmark_accepted(reg):
    """Is this placement the wordmark? See the table above WM_REG_MIN_MSCORE."""
    if reg is None:
        return False
    # A design of which nothing shows is not there, whatever the match scored:
    # the lowest "visible" among 159 checked removals is 0.39.
    if reg["visible"] < WM_REG_MIN_VISIBLE:
        return False
    if reg["score"] >= WM_REG_MIN_SCORE:
        return True
    return reg["mscore"] >= WM_REG_MIN_MSCORE and reg["score"] >= WM_REG_SCORE_FLOOR


def _ell(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dil(m, r):
    """Boolean dilation by a disc of radius r."""
    return cv2.dilate(m.astype(np.uint8), _ell(r)) > 0 if r > 0 else m.astype(bool)


def _wm_occlusion_score(reg):
    """(mscore, visible): how well the photo matches the design over the pixels
    that are NOT car, and what share of the design those pixels cover.

    "Not car" is: as light as the wall just around the strokes, or tinted. A
    roof across the sign is neither, so it drops out of the comparison instead
    of counting as five missing letters. A dealer's own lettering does not drop
    out — it is tint in the wrong places, on wall — and still scores low."""
    lik, placed, L = reg["lik"], reg["placed"], reg["L"]
    g = placed > 0
    ys, xs = np.where(g)
    if len(xs) == 0:
        return 0.0, 0.0
    strong = (lik > 0.30) & _dil(g, 4)
    soft = cv2.GaussianBlur(lik, (0, 0), 1.5)
    ring = _dil(strong, 12) & ~strong & (soft < 0.08)
    if int(ring.sum()) < 50:
        return 0.0, 0.0
    wall_l = float(np.median(L[ring]))
    pad = 8
    y0, y1 = max(0, ys.min() - pad), min(lik.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(lik.shape[1], xs.max() + pad + 1)
    lk, gg, ll = lik[y0:y1, x0:x1], g[y0:y1, x0:x1], L[y0:y1, x0:x1]
    seen = (np.abs(ll - wall_l) < 14.0) | (lk > 0.30)
    visible = float((gg & seen).sum()) / max(1, int(gg.sum()))
    a, t = lk[seen].astype(np.float64), gg[seen].astype(np.float64)
    if len(a) < 200 or t.std() < 1e-6 or a.std() < 1e-6:
        return 0.0, visible
    return float(np.corrcoef(a, t)[0, 1]), visible


def _wm_refine_parts(reg):
    """Place each piece of the design, letting it slide a little from where the
    whole-design match put it. Returns (all pieces in one mask, [one mask per
    piece — "Trust" first]) in `lik` coordinates.

    A piece only moves if moving it genuinely fits better; a piece that is mostly
    hidden behind the car has little to correlate with and stays where the whole
    design says it should be."""
    lik = reg["lik"]
    ox, oy = reg["origin"]
    w, h = reg["w"], reg["h"]
    bx, by = reg["x"] - ox, reg["y"] - oy          # design's corner inside `lik`
    placed = np.zeros(lik.shape[:2], np.uint8)
    pieces = []
    slack = max(4, int(round(0.05 * w)))
    for part in _wm_glyph_parts():
        t = cv2.resize(part, (w, h), interpolation=cv2.INTER_LINEAR)
        t = (t > 60).astype(np.uint8)
        ys, xs = np.where(t > 0)
        if len(xs) == 0:
            pieces.append(np.zeros(lik.shape[:2], np.uint8))
            continue
        px0, px1, py0, py1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        piece = t[py0:py1, px0:px1]
        nx, ny = bx + px0, by + py0                 # nominal position
        sx0, sy0 = max(0, nx - slack), max(0, ny - slack)
        sx1 = min(lik.shape[1], nx + piece.shape[1] + slack)
        sy1 = min(lik.shape[0], ny + piece.shape[0] + slack)
        dx = dy = 0
        win = lik[sy0:sy1, sx0:sx1]
        if win.shape[0] > piece.shape[0] and win.shape[1] > piece.shape[1]:
            r = cv2.matchTemplate(win, piece.astype(np.float32), cv2.TM_CCOEFF_NORMED)
            _, best, _, loc = cv2.minMaxLoc(r)
            nom = r[min(r.shape[0] - 1, max(0, ny - sy0)), min(r.shape[1] - 1, max(0, nx - sx0))]
            if best > nom + 0.02:
                dx, dy = (sx0 + loc[0]) - nx, (sy0 + loc[1]) - ny
        x, y = nx + dx, ny + dy
        xa, ya = max(0, x), max(0, y)
        xb, yb = min(lik.shape[1], x + piece.shape[1]), min(lik.shape[0], y + piece.shape[0])
        one = np.zeros(lik.shape[:2], np.uint8)
        if xb > xa and yb > ya:
            one[ya:yb, xa:xb] = piece[ya - y:yb - y, xa - x:xb - x] * 255
        placed |= one
        pieces.append(one)
    return placed, pieces


# How far a tint pixel may sit from the placed design and still count as wordmark.
# Covers residual misalignment; kept small so a bright roof rail or a chrome trim
# next to a white glyph is not swept in with it.
WM_REG_ENVELOPE_PX = int(os.environ.get("REBRAND_WM_REG_ENVELOPE", "4"))

# Likelihood above which a pixel counts as showing the wordmark's tint.
WM_REG_VISIBLE = float(os.environ.get("REBRAND_WM_REG_VISIBLE", "0.30"))

# Visible specks smaller than this are noise, not sign. Left in, each is dilated
# into a disc and LaMa repaints a spot of perfectly good roof.
WM_REG_MIN_SPECK_PX = int(os.environ.get("REBRAND_WM_REG_MIN_SPECK", "12"))

# Final growth beyond everything selected above.
WM_REG_HALO_PX = int(os.environ.get("REBRAND_WM_REG_HALO", "5"))

# Red variant only: JPEG stores colour at half resolution in 8x8 blocks, so a red
# stroke leaves a faint tint on the wall for a block or two around itself. Left
# outside the mask, LaMa reads that ring as context and paints the colour back —
# measured as 2.8 Lab units of chroma inside the fill against 1.0 for clean wall,
# visible as an orange cloud where "Trust" was. So the mask is grown by
# hysteresis: from the strokes, outward over anything still faintly tinted, up to
# BLEED px. Lightness is stored at full resolution and does not bleed this way,
# and "faintly brighter than the wall" describes half the car, so the white
# variant gets no such growth.
WM_REG_BLEED_PX = int(os.environ.get("REBRAND_WM_REG_BLEED", "12"))
WM_REG_BLEED_LIK = float(os.environ.get("REBRAND_WM_REG_BLEED_LIK", "0.12"))

# ...and only across WALL. The roof beside a red letter is faintly tinted too —
# the same bleed, plus the sign reflected in gloss paint — so "faintly tinted" on
# its own let the growth run 12px into a black roof and LaMa repainted its top
# edge as a white smear. A pixel counts as wall when its lightness is within this
# many L units of the wall around the wordmark. Past the wall, the mask may
# extend only WM_REG_CAR_HALO_PX: enough to take the red fringe off the car's
# edge, not enough to make LaMa redraw the edge itself.
WM_REG_WALL_TOL = float(os.environ.get("REBRAND_WM_REG_WALL_TOL", "14"))
WM_REG_MAX_STRAY_PX = int(os.environ.get("REBRAND_WM_REG_MAX_STRAY", "150"))
WM_REG_CAR_HALO_PX = int(os.environ.get("REBRAND_WM_REG_CAR_HALO", "2"))


def _wm_registered_mask(shape, reg):
    """Full-image inpaint mask: the placed design, limited to where it is showing.

    `placed` says where the wordmark could be; `lik` says where its tint actually
    is. Their overlap is the part of the sign not hidden behind the car — see the
    block comment above WM_REG_MIN_SCORE for why the rest must not be touched."""
    H, W = shape[:2]
    lik, placed, L = reg["lik"], reg["placed"], reg["L"]
    ox, oy = reg["origin"]
    ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    envelope = cv2.dilate(placed, ell(WM_REG_ENVELOPE_PX))
    strong = ((lik > WM_REG_VISIBLE) & (envelope > 0)).astype(np.uint8)
    nn, lab, stt, _ = cv2.connectedComponentsWithStats(strong)
    for i in range(1, nn):
        if stt[i, cv2.CC_STAT_AREA] < WM_REG_MIN_SPECK_PX:
            strong[lab == i] = 0
    if not strong.any():
        return np.zeros((H, W), np.uint8)

    # Wall lightness, read off the untinted pixels just around the strokes. The
    # sign is ON the wall, so most of what borders it is wall; the median is
    # unmoved by the stretch of roof along one side.
    soft = cv2.GaussianBlur(lik, (0, 0), 1.5)           # per-pixel tint is noisy
    ring = (cv2.dilate(strong, ell(WM_REG_BLEED_PX)) > 0) & (strong == 0) & (soft < 0.08)
    wall_like = np.ones(strong.shape, bool)
    if int(ring.sum()) >= 50:
        wall_like = np.abs(L - float(np.median(L[ring]))) < WM_REG_WALL_TOL

    grown = strong
    if reg["tint"] == "chroma" and WM_REG_BLEED_PX > 0:
        reach = cv2.dilate(strong, ell(WM_REG_BLEED_PX)) > 0
        # Stroke tips that fell just outside the envelope — the tail of the
        # underline under "Trust" is drawn a little differently from studio to
        # studio. Fully tinted, right beside the verified wordmark, and small:
        # a large tinted blob this close would be a red car, and is left alone.
        stray = ((lik > WM_REG_VISIBLE) & reach & (strong == 0)).astype(np.uint8)
        nn, lab, stt, _ = cv2.connectedComponentsWithStats(stray)
        for i in range(1, nn):
            if stt[i, cv2.CC_STAT_AREA] <= WM_REG_MAX_STRAY_PX:
                strong[lab == i] = 1
        cand = (((soft > WM_REG_BLEED_LIK) & reach & wall_like) | (strong > 0)).astype(np.uint8)
        # Keep only the faint pixels actually attached to a stroke.
        nn, lab = cv2.connectedComponents(cand)
        keep = np.unique(lab[strong > 0])
        grown = np.isin(lab, keep[keep > 0]).astype(np.uint8)

    local = cv2.dilate(grown * 255, ell(WM_REG_HALO_PX))
    onto_car = cv2.dilate(strong * 255, ell(WM_REG_CAR_HALO_PX)) > 0
    local[~(wall_like | onto_car)] = 0
    m = np.zeros((H, W), np.uint8)
    m[oy:oy + local.shape[0], ox:ox + local.shape[1]] = local
    return m


# --------------------------------------------------------------------------
# Wall fill — taking the sign off the wall without asking LaMa
# --------------------------------------------------------------------------
# LaMa is the wrong tool for most of this job. It was asked to repaint the mask
# from its surroundings, and what surrounds a wall sign on a pickup photo is a
# pickup. Zoomed in on the 134 removals of the first registered version, the
# pattern was plain (2026-12-05):
#
#   - where "Trust" had been, a grey hatched smudge — LaMa continuing the thin
#     tail of the underline that the mask stopped short of
#   - where the mask met a roof rail, the car's own colour poured into the wall
#     as a blob the size of a hand
#   - where it met a roll bar, black blotches
#
# None of that is a masking error; the masks were right. It is a generative
# model inventing content for a region whose true content is known exactly:
# THE WALL, a plain surface lit by a slow gradient. So the visible sign is
# replaced by the wall interpolated from wall pixels only (_wm_smooth_from) —
# deterministic, no model, and by construction unable to draw car into wall.
#
# The danger moves to the other side. A wall fill that lands on the car is a
# hole in the car, where LaMa would at least have painted car back. The first
# prototype cleaned every wall and bit into a tail-light, two roofs and a
# windscreen sticker. So a pixel is only ever filled when ALL of these hold:
#
#   colour   it lies between the wall's colour and the sign's own, measured on
#            this photo — a blend of the two, which is what antialiasing and
#            JPEG make of a stroke edge. A tail-light is red but not that red.
#   place    it belongs to a piece that sits inside the placed design.
#   company  that piece touches nothing else tinted. A letter standing on the
#            wall touches only wall. A letter running into a red roof, or a
#            white roof in the dark studio, is fused with it pixel for pixel;
#            there is no telling where one stops, and those pieces are NOT
#            filled here. They go to LaMa with the old mask, which smears a
#            little and does not punch holes.
#
# The split matters by studio: on light walls nearly every piece is clean and
# LaMa is never called for the wordmark at all; in the dark studio "Trust" is
# clean and a white pickup's roof usually cuts through "Encar".
WM_FILL_FAINT = float(os.environ.get("REBRAND_WM_FILL_FAINT", "0.15"))
WM_FILL_T_MIN = 0.12            # at least this much sign in the blend...
WM_FILL_T_MAX = 1.40            # ...and no more than the sign itself, with slack
WM_FILL_HUE_TOL = 14.0          # Lab units off the wall->sign colour line
WM_FILL_INSIDE = 0.60           # share of a piece that must lie inside the design
# ...and, tighter, on its strokes. Measured over 911 clean pieces from 170 photos:
# 98% scored 0.96 or more. A lamp or a windscreen sticker sitting under a hidden
# letter is a solid blob where the design has strokes and gaps, and lands at
# 0.5-0.7 — it is not sign, and is touched by neither the wall fill nor LaMa.
WM_FILL_ON_STROKES = float(os.environ.get("REBRAND_WM_FILL_ON_STROKES", "0.85"))
# LaMa repaints from context, so a piece that is mostly letter with some car in
# it may still go to LaMa at a lower bar than the wall fill, which may not.
WM_FILL_ON_STROKES_LAMA = float(os.environ.get("REBRAND_WM_FILL_ON_STROKES_LAMA", "0.75"))
WM_FILL_LAMA_GROW_PX = 4        # how far LaMa's mask reaches round a fused piece
# How much of the ground just outside a piece has to be bare wall. The sign is
# painted ON the wall, so a letter of it is bordered by wall wherever the car is
# not in front; a sticker on a windscreen or a lamp in a tailgate is bordered by
# car all the way round. Measured over 1,062 pieces on 167 photos: letters sit
# at 0.45 and up, stickers and lamps at 0.09 and down.
WM_FILL_WALL_CONTACT = float(os.environ.get("REBRAND_WM_FILL_WALL_CONTACT", "0.25"))
# A letter may sit a few pixels off where the whole-design match put it: the
# sign is seen at an angle, so one scale does not fit both ends of it, and the
# script "Trust" wanders most. Shape is judged at the best slide within this
# fraction of the design's width.
WM_FILL_SLIDE_FRAC = 0.03
# The MOAT: the band of wall just outside the strokes, far enough out that a
# letter sitting a pixel or two off its template still leaves it bare. (from,
# to) px for "Trust" — a script, which wanders more — and for "Encar". It has to
# start close in: the letters of "Encar" stand about 8px apart, and a moat that
# starts 5px out does not exist between them, so the walk in _wm_slab ran on to
# the far end of the word and a roof line crossing "Enc" was painted out.
# Starting at 3px is only safe because each letter is placed on its own
# (_wm_fine_placement).
WM_FILL_MOAT_PX = ((6.0, 10.0), (3.0, 6.0))
# Below this share of the showing sign removed, the photo is left alone. Half a
# sign taken off is not a cleaned photo, and once the result is hosted the bulk
# pass will not come back to it.
WM_FILL_MIN_COVERAGE = float(os.environ.get("REBRAND_WM_FILL_MIN_COVERAGE", "0.90"))
# ...and the least of the design, at the size it was placed, that a fill must
# cover before it may be called a removal at all (see where coverage is worked out).
WM_FILL_MIN_OF_DESIGN = float(os.environ.get("REBRAND_WM_FILL_MIN_OF_DESIGN", "0.26"))
# The CAR LINE (_wm_car_below). The sign is on the wall and the car stands in
# front of it, so there is a line — the car's outline — below which nothing is
# sign, whatever colour it is. Every test above this one asks "does this pixel
# look like sign?", and a roof the colour of the sign answers yes: a cream roof
# under a white "E" was painted black on 4 photos of 170, and a red cab lost
# the corner the red "E" stood behind. Looks cannot settle it. Position can.
WM_CAR_FREE_PX = 1.5            # this far from every stroke, a pixel that reads as wall is wall
# ...but a pixel that reads as SOMETHING has to be further out before it is
# believed. A letter glows: two pixels from a white stroke on a dark wall the
# lightness is still 30 above the wall's, which is exactly what a pale roof
# looks like. Measured on one photo, the glow alone drew a car line 20px up the
# side of the "E".
WM_CAR_EV_PX = 3.0
WM_CAR_EV_L = 25.0              # lightness off the wall that means "something is here"
WM_CAR_EV_LIK = 0.50            # ...or this much tint, well above what bleeds off a letter
WM_CAR_MIN_GAP_PX = 4.0         # the car reaching this far above its first plain evidence is believed
WM_CAR_MERGED_LIT = 0.50        # at least this far from wall towards the sign's lightness: could be letter
WM_CAR_BLIND_PX = 3             # the edge of a stem, where a column can see neither ink nor wall
WM_CAR_LONE_STEP_PX = 3.0       # columns whose outlines differ by more than this are not one sighting
WM_CAR_LONE_RISE_PX = 8.0       # a lone sighting this far above, or below, every other near it is not believed
# The SCRIPT has no car line: _wm_car_below reads the columns under "Encar".
# What gives a car away up there is that it is SOLID — matter nowhere near the
# wall's lightness, without the sign's tint, wider than any stroke of the
# script in every direction. Thin-and-dark stands in for a stroke of the script
# that lost its colour to JPEG, and a roof rail lying on a roof, the foot of an
# antenna and the top edge of a cab are thin and dark too: of 162 removals two
# had one of those painted out as script. So where solid matter stands in the
# script's zone, nothing within a few pixels of it is taken for script.
WM_SCRIPT_SOLID_FRAC = 0.09     # of the sign's width: wider than this both ways is not a stroke
WM_SCRIPT_CAR_GUARD_PX = 5      # a rail on the roof, a fin standing on it
# ...and a stroke that lost its colour did not lose its lightness with it (JPEG
# keeps luma at full resolution), so it is no darker than the script's own ink,
# with room for the gold deepening along the word. A black fin is three times that.
WM_SCRIPT_DARK_T = 2.0
# A piece left under the car line counts as sign left standing when it is on
# the design's strokes, stands a letter's height, and this much of what borders
# it is bare wall: a car is not surrounded by wall. (A pillar crossing a stroke
# has wall down both sides and pillar at both ends — about 0.7.)
WM_LEFT_UNDER_WALL = 0.80
# Hand letters that run into the car to LaMa? Off: see remove_wordmark.
WM_FILL_LAMA_FUSED = os.environ.get("REBRAND_WM_FILL_LAMA_FUSED", "0") == "1"
WM_FILL_HALO_PX = 3
WM_FILL_HALO_TOL = 22.0         # lightness: how far from wall a halo pixel may be
WM_FILL_GUARD_PX = 2
WM_FILL_CHROMA_BAND_PX = 8
WM_FILL_MIN_REST_PX = 40        # smaller leftovers of the old mask are rims, not strokes
# RAISED LETTERING. One studio's sign is not painted on the wall, it stands off
# it: each letter has a red face, a grey side as deep as half a stroke, and a
# shadow. Every test above reads the red face. Painted over on its own, the face
# goes and the sides stay, and "Encar" is as readable from its outline as it was
# in red — 20-odd photos of 3,342 went out like that and were counted clean,
# because nothing that looks for the sign's COLOUR can see what is left.
# So what is left is looked for by what it is: matter that is not wall, lying
# against a letter that is coming off, no thicker than a letter, with wall or
# filled letter all the way round it — and nothing of the car's in reach.
WM_FILL_RIM = os.environ.get("REBRAND_WM_FILL_RIM", "1") == "1"
WM_FILL_RIM_REACH = 0.70        # of a stroke: how far from a letter its side may lie
WM_FILL_RIM_THICK = 0.50        # of a stroke: half-thickness above which it is not a side
WM_FILL_RIM_RING = 0.85         # share of its surroundings that must be wall or filled letter
# The car line cannot be asked here. It reads "matter under a stroke" as the
# car's outline, and the side of a raised letter is exactly that: on this sign
# it draws a bar a few columns wide down from every letter, and the sides — 1,411
# of the 1,904 pixels left on one photo — are all "car". A car is wider than
# that. Only the part of the line's verdict that is at least this wide, in
# strokes, is taken as car outright; a narrower bar is given up only if what
# lies under it is bare wall again (this share of it, at most, may be anything
# else); and a side must still not touch what is left.
# Red signs only. In the dark studio the sign is flat, and there the car line is
# the one thing that tells a white pillar standing against dark glass from a
# white letter standing against a dark wall: tried there, this counted a
# pillar as a piece of sign left behind and declined a photo v20 cleaned.
WM_FILL_RIM_CAR_WIDE = 1.2
WM_FILL_RIM_BAR_BARE = 0.10
# THE WALL IS NOT ONE COLOUR. It is lit from one side, and across the width of
# the sign its lightness can run 25 levels — more than WM_REG_WALL_TOL. Held to
# one number, the wall at the far end of the sign stops being "wall": the last
# letter then has no bare wall round it, is taken for a letter run into the car
# and left standing, and is not even counted as left, because that count asks
# the same question. Photos went out reading "r". Where a plane describes the
# ring of wall round the sign better than a constant does, the scene is read
# with the plane taken out.
WM_WALL_TILT = os.environ.get("REBRAND_WM_WALL_TILT", "1") == "1"
WM_WALL_TILT_MIN_SPAN = 10.0    # levels across the sign below which one number does
WM_WALL_TILT_MAX_SPAN = 120.0   # ...and above which this is not lighting (a spot-lit wall measured 84)
WM_WALL_TILT_GAIN = 0.05        # of the ring: how much more of it the plane must explain
WM_WALL_TILT_MIN_FIT = 0.55     # of the ring: how much of it the plane must explain at all
WM_WALL_TILT_MIN_GAIN_PX = 30   # pixels of sign the plane has to account for that one number did not
# WHAT THE PLANE ALONE LETS THROUGH MUST STAND FREE. A piece is taken for a
# letter on the wall when WM_FILL_WALL_CONTACT of the ground round it is bare
# wall — a quarter, low on purpose: a letter half behind a roof is still a
# letter. With the plane out, more of a photo is "wall": the glass of a rear
# window, the wall above a roof box, a roof rail against the light. Pieces the
# one number had left alone for standing on the car then cleared that quarter
# and were painted over: four brake lamps, a tail-light, two roof rails, the
# corner of a roof box, a window pillar, two roof corners and the roof edge of
# a red pickup — twelve photos of the 64 the plane was used on, each piece with
# between 0.26 and 0.58 of its ground on wall. The letters the plane is for
# stand at the dim END of the wall, clear of the car: 0.64 to 0.99 on the same
# 64. So a piece that only the plane clears is held to this bar instead; one the
# single number clears too is not touched by it.
# The bar sits in a gap six hundredths wide, and that is all the room there is:
# at 0.70 three removals the plane finishes well were declined outright, because
# a letter held back keeps its neighbours from being filled. Every promoted
# piece under 0.81 was looked at, original beside result, before it was set.
# A photo of a kind not on the pickup list has not been.
# Cost: a letter on two photos and part of the script on one go back to what
# the single number makes of them, which is what v21 made of them.
WM_WALL_TILT_CONTACT = float(os.environ.get("REBRAND_WM_WALL_TILT_CONTACT", "0.62"))
# THE WALL ROUND A LIT SIGN IS NOT THE WALL. A red sign throws its light and its
# colour onto a glossy wall, a raised one a shadow: in the letters' counters,
# between the letters and for most of a stroke round them the wall is a few
# levels off what it is a hand's width away (+6 and +11 on the two photos this
# was measured on). Painting the letters alone leaves two things. That ring,
# standing exactly where the letters' outlines were. And letters filled with
# the ring's lightness, not the wall's — the fill is interpolated from "known"
# wall, and the nearest known wall WAS the ring. Together they read "Encar" in
# pale grey, on photos the count called clean: nothing is left of the sign's
# colour for any test here to find.
# So the sign comes off as a patch of wall and not as letters. The hull of the
# fill and a margin round it is repainted with it, wherever what stands there is
# bare wall give or take that light, and wall is taken as known only outside it.
# The white sign has the same fault with the sign reversed — its letters stand
# off the wall and shade it, and "Encar" stayed readable as a dark smear on the
# coral wall and as grey traces on the grey one. It was kept out at first for
# fear of the dark studio, where an aerial or a rail crossing the patch is not
# far from the wall's own lightness; 53 white-sign removals compared side by
# side showed no car touched and every smear gone, so it is on for both. The
# second switch turns it off for white signs alone.
WM_FILL_GLOW = os.environ.get("REBRAND_WM_FILL_GLOW", "1") == "1"
WM_FILL_GLOW_BRIGHT = os.environ.get("REBRAND_WM_FILL_GLOW_BRIGHT", "1") == "1"
WM_FILL_GLOW_CLOSE = 1.0        # of a stroke: a gap this wide between filled pixels is inside the sign
WM_FILL_GLOW_REACH = 0.8        # of a stroke: how far round the sign its light is taken to reach
WM_FILL_GLOW_TOL = 30.0         # levels, any channel, from the estimated wall: beyond it a pixel is matter, not light
WM_FILL_GLOW_FEATHER = 1.0      # of a stroke: the patch's edge is blended out over this, on open wall
WM_FILL_GLOW_EASE = 0.5         # of a stroke: ...and over this from the inside, where something stops it
WM_FILL_GLOW_SHADE = float(os.environ.get("REBRAND_WM_FILL_GLOW_SHADE", "2.5"))  # of a stroke: shading wider than this is the wall's, 0 = off
# What a raised letter leaves that is not light: the glint along its bevel, pure
# white, in a line of specks where its edge was. Too far from the wall to be
# light on it, and so not painted — a dotted outline of the word. A speck that
# the patch closes round on every side, thinner than a letter, touching nothing
# that was kept out, is not the car: the car is joined to the rest of the car.
WM_FILL_GLOW_ISLAND_AREA = 1.5  # of a stroke squared: the most such a speck may cover
WM_FILL_GLOW_ISLAND_THICK = 0.3 # of a stroke: its half-thickness at most
_WM_STROKE_FRAC = None
_WM_PIECE_LOG = None            # set to a list to collect per-piece measurements (analysis only)
_WM_CAR_LOG = None              # set to a dict to collect the car line's columns (analysis only)
_WM_DBG = None                  # set to a dict to collect the intermediate maps (analysis only)


def _wm_stroke_frac():
    """Thickest stroke of the design, as a fraction of its width."""
    global _WM_STROKE_FRAC
    if _WM_STROKE_FRAC is None:
        g = _wm_glyph()
        dt = cv2.distanceTransform((g > 0).astype(np.uint8), cv2.DIST_L2, 5)
        _WM_STROKE_FRAC = 2.0 * float(dt.max()) / g.shape[1]
    return _WM_STROKE_FRAC


def _wm_best_overlap(piece, strokes, y0, x0, slack):
    """How many pixels of `piece` (a boolean patch whose corner sits at y0, x0 of
    `strokes`) land on the strokes at the best slide of up to `slack` px."""
    ph, pw = piece.shape
    win = np.zeros((ph + 2 * slack, pw + 2 * slack), np.float32)
    ya, xa = y0 - slack, x0 - slack
    sy0, sx0 = max(0, ya), max(0, xa)
    sy1, sx1 = min(strokes.shape[0], ya + win.shape[0]), min(strokes.shape[1], xa + win.shape[1])
    if sy1 <= sy0 or sx1 <= sx0:
        return 0.0
    win[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa] = strokes[sy0:sy1, sx0:sx1]
    return float(cv2.matchTemplate(win, piece.astype(np.float32), cv2.TM_CCORR).max())


# The SCRIPT, on a light wall, read by lightness as well as by colour.
# "Trust" is a hairline script in a gold that JPEG cannot hold: colour is
# stored at half resolution, so a stroke three pixels wide comes out as a
# smudge of its colour twice as wide and half as strong, or — overexposed — as
# a grey line with no colour in it at all (L 205-230 on a wall of 255, a and b
# within 4 of the wall's). The colour map then sees a blob, or nothing: on two
# photos "rus" and the underline were left legible in pale grey after "Encar"
# had gone. Lightness is stored at full resolution, and the stroke is plainly
# there in it: darker than the wall, and thin.
WM_SCRIPT_THIN_L = 40.0         # this much darker than the wall around it is a full stroke
WM_SCRIPT_TIGHT_PX = 4          # the script's strokes wander this far off the template
# A LINE THROUGH THE SIGN: an antenna, a roofline, a wire. It is thin and dark
# like a stroke of the script, and where it crosses a red letter it takes on
# the letter's colour (JPEG again), so every test passed it and it was painted
# out with the letter — 249 of an antenna's 393 pixels, on a synthetic scene
# that no real photo in the set happened to contain. What a stroke does not do
# is run on, straight, well clear of the design.
WM_LINE_MIN_LEN_PX = 14
WM_LINE_MAX_OFF_PX = 2.0        # how far its pixels may lie off a straight line
WM_LINE_CLEAR_PX = 12           # beyond the design's reach by this much is "well clear"


def _wm_thin_dark(reg, wide=False):
    """0..1: darker than its surroundings and thin (a black top-hat on lightness).

    "Thin" is a width, and there are two of them. Up to 4.5% of the sign's
    width is one stroke of the script, and that is all that may be believed
    anywhere near it: at 7% a roof rail, the fin of an antenna and the edge of
    a cab all pass for script, fused with it, and nine photos that had come
    clean were refused. `wide` is for the places where the script's strokes
    crowd into one blob (the bar of the "T" into the "r"), and is only ever
    read where the placed template says the script's ink is."""
    key = "thin_wide" if wide else "thin_all"
    if key not in reg:
        L = reg["L"]
        k = (max(9, int(round(0.07 * reg["w"]))) if wide else max(7, int(round(0.045 * reg["w"])))) | 1
        hat = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) - L
        reg[key] = np.clip(hat / WM_SCRIPT_THIN_L, 0, 1).astype(np.float32)
    return reg[key]


def _wm_through_lines(thin, placed, reach_px):
    """Pixels of thin dark lines that cross the design and run on beyond it.

    A line is taken from what shows of it CLEAR of the strokes, where nothing
    of the sign can be confused with it, fitted, and followed across the design
    only between the first and the last place it was actually seen. So a line
    that stops short of a letter is not drawn on through it."""
    T = thin > 0.5
    H, W = T.shape
    ink = placed > 0
    clear = T & ~_dil(ink, 3)
    near, far = _dil(ink, reach_px + 2), _dil(ink, reach_px + WM_LINE_CLEAR_PX)
    nn, lab, stt, _ = cv2.connectedComponentsWithStats(clear.astype(np.uint8), connectivity=8)
    out = np.zeros((H, W), np.uint8)
    cy_all, cx_all = np.where(clear)
    for i in range(1, nn):
        if stt[i, cv2.CC_STAT_AREA] < WM_LINE_MIN_LEN_PX:
            continue
        x, y, w, h = (stt[i, cv2.CC_STAT_LEFT], stt[i, cv2.CC_STAT_TOP],
                      stt[i, cv2.CC_STAT_WIDTH], stt[i, cv2.CC_STAT_HEIGHT])
        m = lab[y:y + h, x:x + w] == i
        if int((m & near[y:y + h, x:x + w]).sum()) < 4 or int((m & ~far[y:y + h, x:x + w]).sum()) < 6:
            continue
        ys, xs = np.where(m)
        ys, xs = ys + y, xs + x
        vx, vy, cx, cy = [float(v) for v in cv2.fitLine(
            np.column_stack([xs, ys]).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()]
        t = (xs - cx) * vx + (ys - cy) * vy
        off = np.abs((xs - cx) * vy - (ys - cy) * vx)
        if float(t.max() - t.min()) < WM_LINE_MIN_LEN_PX or float(np.percentile(off, 90)) > WM_LINE_MAX_OFF_PX:
            continue
        # every clear sighting of this same line, on either side of the design
        on = np.abs((cx_all - cx) * vy - (cy_all - cy) * vx) <= 1.5
        ta = (cx_all[on] - cx) * vx + (cy_all[on] - cy) * vy
        t0, t1 = float(ta.min()) - 3.0, float(ta.max()) + 3.0
        cv2.line(out, (int(round(cx + vx * t0)), int(round(cy + vy * t0))),
                 (int(round(cx + vx * t1)), int(round(cy + vy * t1))), 255, 3)
    return (out > 0) & _dil(T, 1) & far


def _wm_fill_lik(reg):
    """The map the REMOVAL reads: reg["lik"], plus thin-and-dark around the
    script when the sign is the coloured one. Acceptance never sees this map —
    "thin and dark" is true of an antenna and a roofline too, and the figures
    for false acceptance were measured on colour alone."""
    if "lik_fill" in reg:
        return reg["lik_fill"]
    lik = reg["lik"]
    if reg["tint"] == "chroma" and len(reg["parts"]) > 1:
        thin = _wm_thin_dark(reg)
        stroke = max(4.0, _wm_stroke_frac() * reg["w"])
        grow = max(4, int(round(0.05 * reg["w"]))) + WM_REG_ENVELOPE_PX + int(round(0.6 * stroke))
        zone = _dil(reg["parts"][0] > 0, grow)
        lik = lik.copy()
        lik[zone] = np.maximum(lik, thin)[zone]
        reg["thin"] = np.where(zone, thin, 0).astype(np.float32)
    reg["lik_fill"] = lik
    return lik


# How well a letter must match, somewhere within its slack, to be placed on its
# own evidence. Raised once to 0.60/0.50 to stop a half-hidden letter wandering
# in a synthetic scene; on the photos that left only "r" trusted, every other
# letter took r's correction, and 12 removals of 204 turned into refusals.
WM_PLACE_SURE = 0.40
WM_PLACE_SURE_SCRIPT = 0.35
WM_PLACE_OFF_LINE_PX = 3        # further than this from the line the letters make: not believed


def _wm_slide(lik, tmpl, nx, ny, slack):
    """Slide a template round its nominal corner (nx, ny) in `lik`.
    Returns (dx, dy, best score, score where it nominally sits)."""
    th, tw = tmpl.shape
    sx0, sy0 = max(0, nx - slack), max(0, ny - slack)
    sx1, sy1 = min(lik.shape[1], nx + tw + slack), min(lik.shape[0], ny + th + slack)
    if sy1 - sy0 <= th or sx1 - sx0 <= tw or not tmpl.any() or tmpl.all():
        return 0, 0, -1.0, -1.0
    r = np.nan_to_num(cv2.matchTemplate(lik[sy0:sy1, sx0:sx1], tmpl.astype(np.float32), cv2.TM_CCOEFF_NORMED),
                      nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, best, _, loc = cv2.minMaxLoc(r)
    iy, ix = ny - sy0, nx - sx0
    nom = float(r[iy, ix]) if 0 <= iy < r.shape[0] and 0 <= ix < r.shape[1] else -1.0
    return (sx0 + loc[0]) - nx, (sy0 + loc[1]) - ny, float(best), nom


def _wm_stamp(dst, tmpl, x, y):
    """OR a boolean template into `dst` with its corner at (x, y), clipped."""
    th, tw = tmpl.shape
    xa, ya, xb, yb = max(0, x), max(0, y), min(dst.shape[1], x + tw), min(dst.shape[0], y + th)
    if xb > xa and yb > ya:
        dst[ya:yb, xa:xb] |= tmpl[ya - y:yb - y, xa - x:xb - x].astype(np.uint8) * 255


def _wm_fine_placement(reg):
    """The design placed letter by letter: (all of it, ["Trust", "Encar"]).

    The whole-design match fits one scale and one position. The sign hangs on a
    wall the camera sees at an angle, so its near end is larger than its far
    end, and a placement that fits "car" can sit eight pixels off "E" and off
    the script above it — enough for a letter to fail every shape test and be
    left standing ("st" and the underline, on 3 photos of 170), and enough to
    force the moat so far out that it vanishes between letters.

    So each letter of "Encar" slides on its own, and "Trust" slides and is
    resized. A letter the car hides has nothing to hold on to and takes its
    neighbour's correction instead. This is used for REMOVAL only: acceptance is
    still scored on the rigid placement, because five letters free to move can
    find a fit in any texture, and the 0-in-74 false-accept figure was measured
    without that freedom."""
    if "fine" in reg:
        return reg["fine"]
    lik = _wm_fill_lik(reg)
    slack = max(4, int(round(0.05 * reg["w"])))
    out = []
    for pi, P in enumerate(reg["parts"]):
        one = np.zeros(lik.shape[:2], np.uint8)
        ys, xs = np.where(P > 0)
        if len(xs) == 0:
            out.append(one)
            continue
        if pi == 0 and len(reg["parts"]) > 1:
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            crop = (P[y0:y1, x0:x1] > 0).astype(np.uint8)
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            best = (-1.0, crop, x0, y0)
            base = None
            for sc in (1.0, 0.92, 0.96, 1.04, 1.08, 1.12):
                t = crop if sc == 1.0 else (cv2.resize(crop * 255, None, fx=sc, fy=sc,
                                                       interpolation=cv2.INTER_LINEAR) > 110).astype(np.uint8)
                nx, ny = int(round(cx - t.shape[1] / 2.0)), int(round(cy - t.shape[0] / 2.0))
                dx, dy, sco, nom = _wm_slide(lik, t, nx, ny, slack)
                if sc == 1.0:
                    base = nom
                if sco > best[0]:
                    best = (sco, t, nx + dx, ny + dy)
            if best[0] >= WM_PLACE_SURE_SCRIPT and base is not None and best[0] > base + 0.02:
                _wm_stamp(one, best[1], best[2], best[3])
            else:
                one = (P > 0).astype(np.uint8) * 255
            out.append(one)
            continue
        nn, lab, stt, cen = cv2.connectedComponentsWithStats((P > 0).astype(np.uint8), connectivity=8)
        order = sorted(range(1, nn), key=lambda i: cen[i][0])
        moves = []
        for i in order:
            x, y, w, h = (stt[i, cv2.CC_STAT_LEFT], stt[i, cv2.CC_STAT_TOP],
                          stt[i, cv2.CC_STAT_WIDTH], stt[i, cv2.CC_STAT_HEIGHT])
            t = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            dx, dy, sco, nom = _wm_slide(lik, t, x, y, slack)
            sure = sco >= WM_PLACE_SURE
            moves.append([t, x, y, (dx, dy) if (sure and sco > nom + 0.02) else (0, 0), sure, x + w / 2.0])
        # The corrections are not five independent numbers. The sign is flat and
        # seen at an angle, so they run in a straight line along the word: on
        # 12 photos measured, "E" wanted to go up 1-4px and "r" down 3-7px, in
        # step. Two things follow. A letter that cannot be placed (hidden, or
        # half behind a roof, where it correlates best wherever its template
        # overlaps the stump most) takes its place on that line — not its
        # neighbour's correction, which three letters along is 5px wrong and
        # left "E" and "n" standing on 12 photos of 204. And a letter that
        # thinks it can be placed but sits well off the line is wrong.
        held = [k for k, m in enumerate(moves) if m[4]]
        trend = None
        if len(held) >= 3:
            cx = np.array([moves[k][5] for k in held], np.float32)
            trend = []
            for a in (0, 1):
                v = np.array([moves[k][3][a] for k in held], np.float32)
                sl = [(v[j] - v[i]) / (cx[j] - cx[i]) for i in range(len(held)) for j in range(i + 1, len(held))]
                m_ = float(np.median(sl))                       # Theil-Sen: one wild letter cannot tilt it
                trend.append((m_, float(np.median(v - m_ * cx))))
        for k, m in enumerate(moves):
            if trend is not None:
                on_line = tuple(int(round(tm * m[5] + tc)) for tm, tc in trend)
                if not m[4] or max(abs(m[3][0] - on_line[0]), abs(m[3][1] - on_line[1])) > WM_PLACE_OFF_LINE_PX:
                    m[3] = (int(np.clip(on_line[0], -slack, slack)), int(np.clip(on_line[1], -slack, slack)))
            elif not m[4] and held:
                m[3] = moves[min(held, key=lambda j: abs(j - k))][3]
            _wm_stamp(one, m[0], m[1] + m[3][0], m[2] + m[3][1])
        out.append(one)
    placed = np.zeros(lik.shape[:2], np.uint8)
    for one in out:
        placed |= one
    reg["fine"] = (placed, out)
    return reg["fine"]


def _wm_car_below(parts, lik, L8, wall_l, stroke, thin_map=False):
    """Pixels at or below the car's outline, under and beside "Encar".

    Returns (below, gap, merged): the car, the sign seen through it, and a
    likelihood for letter the tint map could not see (zero elsewhere).

    Read column by column, from the top of the word down, from two kinds of
    pixel that cannot be mistaken:
      - away from every stroke the design says WALL. Tint there, or lightness
        that is not the wall's, is something standing in front of it;
      - in the core of a stroke the design says INK. No ink there is a letter
        hidden behind something.
    The first such evidence in a column is where the car begins, and everything
    below it is car — its windows too, which on a dark wall look exactly like
    wall. One kind of pixel says nothing: ink where the design says ink. That
    is the letter, or a roof of the letter's colour, and the column cannot tell.
    So when a column's evidence begins directly under such a run, the outline is
    somewhere inside the run, and it is taken from the nearest columns that DO
    see it — the gaps between letters, the counters, the wall left of the "E" —
    and drawn across as a straight line. A roofline is close enough to straight
    over the width of one letter.

    `thin_map` says the tint map is the white top-hat, which passes only what
    is THIN. A white letter standing on a white roof is not thin where the two
    meet: the bar of the "E" and the arch of the "n" are one mass with the roof
    for up to nine rows above it, and read as "no ink" exactly like the roof
    does. Taken at its word that put the outline at the top of the stump and
    left the stump standing — a quarter of the visible sign in one test scene,
    reported as a finished job. So the outline is drawn twice: once believing
    "no ink" (which can only err upward, so it protects), and once believing it
    only where the pixel is DARK, which a letter never is. Where the second
    outline is lower and is vouched for by columns that see the roof exactly,
    the rows between the two are letter — provided bare wall lies on both
    sides of them along the row. The corner of a cab, which a straight line
    between two gaps would cut off just the same, has car on one side."""
    H, W = lik.shape[:2]
    below = np.zeros((H, W), bool)
    merged = np.zeros((H, W), np.float32)
    E = parts[-1] > 0
    ys, xs = np.where(E)
    if len(xs) == 0:
        return below, below, merged
    top, bot = max(0, int(ys.min()) - 1), int(ys.max())
    limit = min(H - 1, bot + max(6, int(round(stroke))))
    xa, xb = max(0, int(xs.min()) - 8), min(W, int(xs.max()) + 9)
    ink = np.zeros((H, W), bool)
    for P in parts:
        ink |= P > 0
    dist = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    core = cv2.erode(E.astype(np.uint8), _ell(2)) > 0
    off_wall = np.abs(L8 - wall_l) >= WM_CAR_EV_L
    no_ink = core & (lik < WM_FILL_FAINT)
    seen = core & (lik >= WM_REG_VISIBLE)                 # ink where ink belongs: says nothing
    free_car = (dist >= WM_CAR_EV_PX) & ((lik > WM_CAR_EV_LIK) | off_wall)
    sign_l = None
    if int(seen.sum()) >= 30:
        # Closer in than that, only what is as far from the wall as the sign
        # itself: a roof-rack bar crossing the 4px gap between two letters is
        # as bright there as it is anywhere, and a letter's glow is not. This
        # is what lets the gaps between letters see a rack at all.
        sign_l = float(np.median(L8[seen]))
        gap_l = max(WM_CAR_EV_L, 0.5 * abs(sign_l - wall_l))
        free_car |= (dist >= WM_CAR_FREE_PX) & (np.abs(L8 - wall_l) >= gap_l)
    wall = (dist >= WM_CAR_FREE_PX) & (lik < WM_REG_VISIBLE) & ~off_wall
    # Clear of every stroke, off the wall's lightness, and carrying none of the
    # sign's tint: whatever this is, it is not a letter sitting off its template.
    plain = (dist >= WM_CAR_EV_PX) & off_wall & (lik < WM_FILL_FAINT)
    n = limit - top + 1
    reach = max(12, int(round(0.30 * (int(xs.max()) - int(xs.min()) + 1))))
    rows = np.arange(H, dtype=np.float32)[:, None]

    def outline(hidden):
        car = free_car | hidden
        first = np.full(W, np.inf)
        low = np.zeros(W)
        exact = np.zeros(W, bool)
        for x in range(xa, xb):
            c, w_, s_ = car[top:limit + 1, x], wall[top:limit + 1, x], seen[top:limit + 1, x]
            cr, hd, pl = core[top:limit + 1, x], hidden[top:limit + 1, x], plain[top:limit + 1, x]
            y = 0
            while y < n:
                # three rows of it, not a speck; and not ink that merely sits a
                # pixel off its template, which has visible letter below it and
                # bare wall below that
                if c[y] and int(c[y:y + 4].sum()) >= min(3, n - y) and not w_[y:y + 3].any():
                    nc = int(cr[y:].sum())
                    if nc < 4 or int(hd[y:].sum()) >= 0.6 * nc or not w_[y:].any():
                        break
                    # ...which is a worry about the sign's own ink only. A silver
                    # bracket above a red roof rail is no letter, though the
                    # rail under it reads as one and a white cab below that
                    # reads as wall; turned away here, it left a rail and a lamp
                    # standing where a hidden "E" would be to be counted as sign.
                    if int(pl[y:y + 4].sum()) >= min(3, n - y):
                        break
                y += 1
            if y >= n:
                continue
            # Seen exactly only if bare wall lies right above it. Anything else
            # above — visible ink, or the rim of a stroke, which is neither wall
            # nor core and says nothing for the whole height of a stem — and the
            # outline may be anywhere up to the last bare wall.
            k = y - 1
            while k >= max(0, y - 3) and not (w_[k] or s_[k]):
                k -= 1
            if y == 0 or (k >= 0 and w_[k]):
                exact[x] = True
                low[x] = y + top
            else:
                while k >= 0 and not w_[k]:
                    k -= 1
                low[x] = k + 1 + top
            first[x] = y + top
        # Columns that see the outline. A column that sees NO car is not one of
        # them: on a dark wall a black roof rack and a dark window read as wall,
        # and "nothing here" from such a column pulled the line down off a roof.
        # With an outline on one side only, the line is held level from that side.
        cols = np.where(exact & np.isfinite(first))[0]
        # ...and not a column that stands alone against its neighbours. Where a
        # letter sits three rows off its template, one column down the edge of
        # its stem finds "no ink" at the top and nothing to contradict it below,
        # and reports a car 30 rows above where the columns on either side see
        # bare wall. As a source that one column tilted the outline across both
        # stems of an "n" and left the letter standing. A car has width: its
        # outline is seen by more than two columns, or agrees with those near it.
        if len(cols) > 2:
            keep = np.ones(len(cols), bool)
            brk = np.where((np.diff(cols) > 1) | (np.abs(np.diff(first[cols])) > WM_CAR_LONE_STEP_PX))[0] + 1
            runs = np.split(np.arange(len(cols)), brk)
            wide = np.zeros(len(cols), bool)
            for run in runs:
                wide[run] = len(run) > 2
            for run in runs:
                if len(run) > 2:
                    continue
                top_ = float(first[cols[run]].max())
                sides = []
                for side in (np.arange(run[0] - 1, -1, -1), np.arange(run[-1] + 1, len(cols))):
                    side = side[np.abs(cols[side] - cols[run[0]]) <= reach]
                    if len(side):
                        # the nearest sighting more than two columns wide, else
                        # the nearest of any: two lone columns do not vouch for
                        # each other, and an antenna 60px away does not either
                        w_ = side[wide[side]]
                        sides.append(float(first[cols[w_[0] if len(w_) else side[0]]]))
                bot_ = float(first[cols[run]].min())
                if sides and (all(top_ < v - WM_CAR_LONE_RISE_PX for v in sides)
                              or all(bot_ > v + WM_CAR_LONE_RISE_PX for v in sides)):
                    keep[run] = False
            cols = cols[keep]
        line = first.copy()
        vouched = exact & np.isfinite(first)
        for x in np.where(np.isfinite(first) & ~exact)[0]:
            i = int(np.searchsorted(cols, x))
            l = cols[i - 1] if i > 0 and x - cols[i - 1] <= reach else None
            r = cols[i] if i < len(cols) and cols[i] - x <= reach else None
            if l is None and r is None:
                continue
            vouched[x] = True
            if l is not None and r is not None:
                v = first[l] + (first[r] - first[l]) * (x - l) / float(r - l)
            else:
                v = first[l if l is not None else r]
            v = min(max(v, low[x]), first[x])
            if first[x] - v >= WM_CAR_MIN_GAP_PX:
                line[x] = v
        return line, vouched, (first, low, exact)

    def under(line):
        # One column on its own is noise, and a one-pixel stripe of letter left
        # standing is worse than what this is here to prevent.
        big = np.where(np.isfinite(line), line, 1e6)
        pad = np.pad(big, 2, mode="edge")
        med = np.median(np.stack([pad[i:i + W] for i in range(5)]), axis=0)
        m = rows >= (med[None, :] - 1.0)
        m[:, :xa] = False
        m[:, xb:] = False
        return m, med

    line, _, (first, low, exact) = outline(no_ink)
    below, med = under(line)
    if thin_map and sign_l is not None and abs(sign_l - wall_l) >= 2 * WM_CAR_EV_L:
        lit = (L8 - wall_l) / (sign_l - wall_l)
        dark = no_ink & (lit < WM_CAR_MERGED_LIT)
        if int(dark.sum()) != int(no_ink.sum()):
            line2, vouched, _ = outline(dark)
            sure, med2 = under(np.where(vouched, line2, line))
            stump = below & ~sure & _wm_between(free_car | dark | wall, wall)
            if _WM_CAR_LOG is not None:
                _WM_CAR_LOG.update(line2=line2, vouched=vouched, stump=stump, sure=sure)
            if stump.any():
                below = (below | sure) & ~stump
                take = stump & _dil(E, 1) & (lit >= WM_CAR_MERGED_LIT)
                merged[take] = np.clip(lit[take], 0, 1)
                med = np.where(np.isfinite(med2), med2, med)
    # The columns down the edge of a stem see nothing at all: their pixels are
    # neither the core of a stroke nor clear of one, so they have no outline of
    # their own, and a roof strip was painted over three pixels wide exactly
    # there while the columns on both sides knew it for car. What stands beside
    # them decides. With car on one side only, that side wins: a sliver of
    # letter left at the end of a roof is a blemish, a sliver of roof painted
    # as wall is damage.
    blind = ~core & (dist < WM_CAR_FREE_PX)
    k = np.ones((1, 2 * WM_CAR_BLIND_PX + 1), np.uint8)
    below |= (cv2.dilate(below.astype(np.uint8), k) > 0) & blind
    if _WM_CAR_LOG is not None:
        _WM_CAR_LOG.update(first=first, low=low, exact=exact, line=line, med=med, top=top, limit=limit, xa=xa, xb=xb)
    # Below the line is not all car: a roof rail stands off the roof, and the
    # letters show through the gap under it. That is sign we are choosing not
    # to touch, and it has to be owned up to. Ink below the line with bare wall
    # on both sides of it is seen THROUGH the car; ink with car on either side
    # is the car — the rail itself, the same silver as the letters.
    gap = below & seen & _wm_between(free_car | no_ink | wall, wall)
    return below, gap, merged


def _wm_last_seen(flag, value):
    """For each pixel, `value` at the nearest flagged pixel to its left on the
    same row (itself included); False where there is none."""
    h, w = flag.shape
    idx = np.maximum.accumulate(np.where(flag, np.arange(w)[None, :], -1), axis=1)
    return value[np.arange(h)[:, None], np.clip(idx, 0, w - 1)] & (idx >= 0)


def _wm_between(flag, value):
    """Pixels whose nearest flagged pixel on BOTH sides along the row has `value`."""
    return _wm_last_seen(flag, value) & _wm_last_seen(flag[:, ::-1], value[:, ::-1])[:, ::-1]


def _wm_slab(moat, moat_tinted):
    """Where the tint is a slab of something rather than a stroke of the sign.

    Walk out from a pixel in two opposite directions until the moat. Beside a
    letter on the wall the moat is bare on at least one side of every such pair.
    Under the design, a roof, a rail, a pillar, a lamp or a sticker carries on
    through the moat both ways — that is what makes it a slab. Rows, columns
    and both diagonals are tried, since pillars and rails cross at a slant.

    Local on purpose: an antenna through the "n" costs the pixels at the
    crossing, not the letter. An area test (how much of the moat near here is
    tinted) could not do this — under a roof strip 20px deep the moat is half
    wall and half window, and the roof got painted over."""
    hv = _wm_between(moat, moat_tinted) | _wm_between(moat.T, moat_tinted.T).T
    h, w = moat.shape
    side = int(np.ceil(np.hypot(h, w))) + 2
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 45, 1.0)
    M[0, 2] += side / 2.0 - w / 2.0
    M[1, 2] += side / 2.0 - h / 2.0
    Mi = cv2.invertAffineTransform(M)

    def turn(m):
        return cv2.warpAffine(m.astype(np.uint8), M, (side, side), flags=cv2.INTER_NEAREST) > 0

    rm, rt = turn(moat), turn(moat_tinted)
    dg = _wm_between(rm, rt) | _wm_between(rm.T, rt.T).T
    return hv | (cv2.warpAffine(dg.astype(np.uint8), Mi, (w, h), flags=cv2.INTER_NEAREST) > 0)


def _wm_wall_tilt(L8, ring, wall_l, box):
    """The wall's lightness as a plane, less its level: what to take off the
    crop so that one number describes the wall again. None when one number
    already does, or when no plane does. `box` is the sign's (x0, y0, x1, y1) in
    the crop — the span that matters is the one across the sign. See
    WM_WALL_TILT."""
    ys, xs = np.nonzero(ring)
    if xs.size < 400:
        return None
    v = L8[ring].astype(np.float64)
    xm, ym = float(xs.mean()), float(ys.mean())
    X = np.stack([np.ones(xs.size), xs - xm, ys - ym], 1)
    n0 = int((np.abs(v - wall_l) < WM_REG_WALL_TOL).sum())
    coef = np.array([wall_l, 0.0, 0.0])
    # Trimmed, and tightened as it goes: the car is in the ring too, and a fit
    # that listens to it tilts the wall towards the roof.
    for tol in (36.0, 26.0, 18.0, WM_REG_WALL_TOL, WM_REG_WALL_TOL):
        m = np.abs(v - X @ coef) < tol
        if int(m.sum()) < 300:
            return None
        coef = np.linalg.lstsq(X[m], v[m], rcond=None)[0]
    n1 = int((np.abs(v - X @ coef) < WM_REG_WALL_TOL).sum())
    if _WM_DBG is not None:
        _WM_DBG["tilt"] = {"n0": n0 / v.size, "n1": n1 / v.size, "dx": float(coef[1]), "dy": float(coef[2]),
                           "span": float(abs(coef[1]) * (box[2] - box[0]) + abs(coef[2]) * (box[3] - box[1]))}
    if n1 < n0 + WM_WALL_TILT_GAIN * v.size or n1 < WM_WALL_TILT_MIN_FIT * v.size:
        return None
    x0, y0, x1, y1 = box
    span = abs(coef[1]) * (x1 - x0) + abs(coef[2]) * (y1 - y0)
    if not (WM_WALL_TILT_MIN_SPAN <= span <= WM_WALL_TILT_MAX_SPAN):
        return None
    yy, xx = np.mgrid[0:L8.shape[0], 0:L8.shape[1]]
    return (coef[1] * (xx - xm) + coef[2] * (yy - ym)).astype(np.float32)


def _wm_sign_pixels(reg, crop):
    """_wm_sign_pixels_with, under whichever reading of the wall leaves less of
    the sign unaccounted for: one lightness, or a plane (WM_WALL_TILT).

    The plane is not trusted on its own word. Where a grey cargo box stands in
    the ring of wall it is a step, not a slope, and a plane laid through it
    took the wall away from the letter beside the box: a "c" that had been
    repainted was left standing. So both readings are made and compared on
    what they leave — letters neither repainted nor counted as on the car."""
    if WM_WALL_TILT:
        tilted = _wm_sign_pixels_with(reg, crop, True)
        if tilted is not False:
            flat = _wm_sign_pixels_with(reg, crop, False)
            use = False
            if tilted is not None and flat is not None:
                rest = lambda sp: int((sp[2]["fused"] | sp[2]["left"]).sum())
                use = (rest(tilted) + WM_WALL_TILT_MIN_GAIN_PX < rest(flat)
                       and int(tilted[2]["sign"].sum()) >= int(flat[2]["sign"].sum()))
            if _WM_DBG is not None:
                _WM_DBG["tilt_applied"] = use
            # The plane may finish a removal. It may not be the reason for one.
            # Its work is the letter at the dim end of the wall that one number
            # left standing, on a photo that was being cleaned anyway (56 on the
            # pickup list, up to 2,800 pixels of sign each). On six more it
            # lifted the coverage of a photo the flat reading had declined over
            # the bar — and one of those was a red pickup whose roof corner and
            # door mirror were in the fill under EITHER reading: the decline was
            # the only thing keeping that fill off the car. Three of the six
            # came out clean, one fair, one with pieces of letters left. Not a
            # trade worth a car, so what the flat reading declines stays declined.
            if use and flat[2]["coverage"] < WM_FILL_MIN_COVERAGE <= tilted[2]["coverage"]:
                tilted[2]["coverage"] = flat[2]["coverage"]
            return tilted if use else flat
    if _WM_DBG is not None:
        _WM_DBG["tilt_applied"] = False
    return _wm_sign_pixels_with(reg, crop, False)


def _wm_sign_pixels_with(reg, crop, tilted):
    """Which pixels are sign-on-wall, certain enough to paint wall over.

    `tilted` reads the wall as a plane; the answer is then False when no plane
    applies (the flat reading is the only one).

    Returns (fill, known, ctx) as boolean maps in `lik` coordinates — the pixels
    to replace, the wall pixels to interpolate from, and what the fill needs —
    or None when the scene cannot be read at all. `fill` may be empty: every
    piece of the sign fused with the car. ctx then still says which pieces are
    sign that LaMa should take ("fused") and which are not sign and must be left
    alone by everyone ("not_sign"). See the block comment above."""
    lik, L8 = _wm_fill_lik(reg), reg["L"]
    thin = reg.get("thin")
    placed, parts = _wm_fine_placement(reg)
    stroke = max(4.0, _wm_stroke_frac() * reg["w"])
    through = _wm_through_lines(_wm_thin_dark(reg), placed, WM_REG_ENVELOPE_PX + int(round(0.6 * stroke)))
    if through.any() and lik is not reg["lik"]:
        lik = lik.copy()
        lik[through] = reg["lik"][through]          # not a stroke of the script, however thin and dark
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    Ls, A, B = lab[:, :, 0] * (100.0 / 255.0), lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0
    tint, faint = lik > WM_REG_VISIBLE, lik > WM_FILL_FAINT
    soft = cv2.GaussianBlur(lik, (0, 0), 1.5)
    env = _dil(placed > 0, WM_REG_ENVELOPE_PX)
    reach_px = WM_REG_ENVELOPE_PX + int(round(0.6 * stroke))
    reach = _dil(placed > 0, reach_px)
    # Tinted BODIES clear of the design: car, lamps, other signage. Opened so a
    # thin tail of the underline does not count as one.
    bodies = cv2.morphologyEx((tint & ~reach).astype(np.uint8), cv2.MORPH_OPEN, _ell(2)) > 0

    s0 = tint & env
    if int(s0.sum()) < WM_REG_MIN_SPECK_PX:
        return None
    ring = _dil(s0, max(12, int(round(stroke)))) & ~_dil(s0, 2) & (soft < 0.08) & ~_dil(bodies, 3)
    if int(ring.sum()) < 50:
        return None
    wall_l = float(np.median(L8[ring]))
    L8_flat, wall_l_flat = L8, wall_l
    if tilted:
        py, px = np.nonzero(placed > 0)
        tilt = _wm_wall_tilt(L8, ring, wall_l, (int(px.min()), int(py.min()), int(px.max()), int(py.max())))
        if tilt is None:
            return False
        # Everything below asks "how far is this from the wall" — of the
        # lightness. Taking the plane out here answers it for all of them.
        L8 = L8 - tilt
        Ls = Ls - tilt * (100.0 / 255.0)
        wall_l = float(np.median(L8[ring]))
    wall_like = np.abs(L8 - wall_l) < WM_REG_WALL_TOL
    near_wall = np.abs(L8 - wall_l) < 40.0
    wall_like_flat = np.abs(L8_flat - wall_l_flat) < WM_REG_WALL_TOL    # see WM_WALL_TILT_CONTACT
    wsel = ring & wall_like
    if int(wsel.sum()) < 30:
        wsel = ring
    WL, WA, WB = float(np.median(Ls[wsel])), float(np.median(A[wsel])), float(np.median(B[wsel]))
    wall_lik = float(np.median(lik[wsel]))
    below, seen_through, merged = _wm_car_below(parts, lik, L8, wall_l, stroke, thin_map=reg["tint"] == "bright")
    if tilted:
        # The plane may add wall. It may not take away car: with the plane out,
        # a roof can come to within tolerance of the wall and drop off the car
        # line, and the car line is what keeps a roof the colour of the sign
        # from being painted. The line drawn without the plane still holds.
        below = below | _wm_car_below(parts, lik, L8_flat, wall_l_flat, stroke, thin_map=reg["tint"] == "bright")[0]
    car_s = np.zeros(tint.shape, bool)          # see WM_SCRIPT_SOLID_FRAC
    if len(parts) > 1:
        k = max(9, int(round(WM_SCRIPT_SOLID_FRAC * reg["w"]))) | 1
        matter = (np.abs(L8 - wall_l) >= WM_CAR_EV_L) & (reg["lik"] < WM_FILL_FAINT)
        matter = cv2.morphologyEx(matter.astype(np.uint8), cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        car_s = (_dil(matter, WM_SCRIPT_CAR_GUARD_PX) & _dil(parts[0] > 0, reach_px)
                 & ~_dil(parts[-1] > 0, WM_REG_ENVELOPE_PX + 2))
    if thin is not None:
        # Where the script's strokes run together, on the template's word for
        # it — and only where the colour has gone, which is the case this is
        # for. Dark pixels of some other hue there are JPEG's overshoot in the
        # thick of "st"; given tint they fail the colour test in a mesh fine
        # enough to count as one solid body, and the letters round it are then
        # left standing to keep clear of it.
        on_script = _dil(parts[0] > 0, 2) & ~through & (np.hypot(A - WA, B - WB) <= WM_FILL_HUE_TOL)
        blob = np.where(on_script, _wm_thin_dark(reg, wide=True), 0).astype(np.float32)
        thin = np.maximum(thin, blob)
        merged = np.maximum(merged, blob)
    if merged.any():
        # letter the top-hat could not tell from the roof it stands on
        lik = np.maximum(lik, merged)
        tint, faint = lik > WM_REG_VISIBLE, lik > WM_FILL_FAINT
        soft = cv2.GaussianBlur(lik, (0, 0), 1.5)

    # colour: on the line from wall to this part's own colour
    gate = np.zeros(tint.shape, bool)
    col = np.zeros(tint.shape, bool)
    dark_s = np.zeros(tint.shape, bool)         # see WM_SCRIPT_DARK_T
    for pi, P in enumerate(parts):
        core_px = tint & (P > 0) & ~below & ~car_s & ~_dil(bodies, max(2, int(round(0.5 * stroke))))
        if int(core_px.sum()) < 25:
            continue
        # The script's colour is read off its COLOUR. Ranked by the fill map,
        # the "least blended" pixels of a script lying across a black cab are
        # the cab — thin, dark, top of the scale — and the cab then passes for
        # the sign's own ink.
        rank = reg["lik"] if (pi == 0 and thin is not None) else lik
        sel = core_px & (rank >= np.percentile(rank[core_px], 60))   # least-blended pixels
        SL, SA, SB = float(np.median(Ls[sel])), float(np.median(A[sel])), float(np.median(B[sel]))
        d_l, cab = SL - WL, np.array([SA - WA, SB - WB], np.float32)
        cmag = float(np.hypot(cab[0], cab[1]))
        if abs(d_l) < 6 and cmag < 8:
            continue                                                 # sign indistinguishable from wall
        ok = faint.copy()
        if abs(d_l) >= 6:
            t_l = (Ls - WL) / d_l
            # "Trust" is a script with a colour gradient along it; no upper bound there.
            # The white sign is lit from one side — its "E" can be half as bright
            # again as its "r" — and what keeps a white roof out of it is that
            # the tint map only passes what is thin, not how bright it is.
            hi = 3.0 if (pi == 0 or cmag < 8) else WM_FILL_T_MAX
            ok &= (t_l >= (WM_FILL_T_MIN if cmag < 8 else -0.15)) & (t_l <= hi)
        if cmag >= 8:
            u = cab / cmag
            pa, pb = A - WA, B - WB
            along = (pa * u[0] + pb * u[1]) / cmag
            # A stroke of the script may have lost its colour; it may not have
            # gained another one.
            lo = np.where(thin > WM_REG_VISIBLE, -0.15, WM_FILL_T_MIN) if (pi == 0 and thin is not None) else WM_FILL_T_MIN
            # Nor is there one colour to measure the script against: its gold
            # deepens along the word, and where JPEG pooled the colour of two
            # strokes a pixel carries twice what the stroke's own centre does.
            ok &= (along >= lo) & (along <= (3.0 if pi == 0 else WM_FILL_T_MAX)) & (
                np.abs(pb * u[0] - pa * u[1]) <= WM_FILL_HUE_TOL)
            if pi == 0 and thin is not None and abs(d_l) >= 6:
                dark_s = (thin > WM_REG_VISIBLE) & (along < WM_FILL_T_MIN) & (t_l > WM_SCRIPT_DARK_T)
        else:
            ok &= np.hypot(A - WA, B - WB) <= WM_FILL_HUE_TOL + cmag
        col |= ok
        # The thin script may sit a few pixels off the template; the bold word does not.
        gate |= ok & _dil(P > 0, reach_px if pi == 0 else WM_REG_ENVELOPE_PX + 2)
    through = through | dark_s
    gate &= ~below & ~through & ~car_s
    if _WM_DBG is not None:
        _WM_DBG.update(gate_col=gate.copy(), col=col.copy(), tint=tint.copy(), thin=thin, through=through)

    # Tinted pixels the colour test dropped. JPEG noise inside a stroke comes as
    # small islands ringed by sign or wall, and is taken back in. Anything else —
    # a body that runs on out of the design, an island hugging the car — stays out.
    other = (tint & ~gate).astype(np.uint8)
    nn, labc, stt, _ = cv2.connectedComponentsWithStats(other, connectivity=8)
    big = max(60, int(0.5 * stroke * stroke))
    real = np.zeros(nn, bool)
    real[np.unique(labc[bodies])] = True
    real[0] = False
    for i in range(1, nn):
        if real[i]:
            continue
        if stt[i, cv2.CC_STAT_AREA] > big:
            real[i] = True
    body = real[labc] | bodies      # tinted matter with substance: car, lamp, sticker
    for i in range(1, nn):
        if real[i]:
            continue
        x, y, w, h = (stt[i, cv2.CC_STAT_LEFT], stt[i, cv2.CC_STAT_TOP],
                      stt[i, cv2.CC_STAT_WIDTH], stt[i, cv2.CC_STAT_HEIGHT])
        y0, y1, x0, x1 = max(0, y - 4), min(tint.shape[0], y + h + 4), max(0, x - 4), min(tint.shape[1], x + w + 4)
        c = labc[y0:y1, x0:x1] == i
        if float((c & env[y0:y1, x0:x1]).sum()) < 0.8 * stt[i, cv2.CC_STAT_AREA]:
            continue        # tint in the gaps BETWEEN strokes is not noise inside one
        if (c & (below | through | car_s)[y0:y1, x0:x1]).any():
            continue        # nor is anything on the car
        rg = _dil(c, 2) & ~c
        if float((rg & (gate[y0:y1, x0:x1] | near_wall[y0:y1, x0:x1])).sum()) >= 0.8 * max(1, int(rg.sum())):
            gate[y0:y1, x0:x1] |= c
    other = tint & ~gate

    # A body beyond the design that is largely sign-COLOURED is a car the colour
    # of the sign (a red pickup under a red "Encar"). Keep well clear of it.
    twin = np.zeros(tint.shape, bool)
    nb, labb, stb, _ = cv2.connectedComponentsWithStats(bodies.astype(np.uint8), connectivity=8)
    for i in range(1, nb):
        if stb[i, cv2.CC_STAT_AREA] >= 40:
            c = labb == i
            if float(col[c].mean()) >= 0.30:
                twin |= c

    # Shape, pixel by pixel: a letter's ink stops at the letter's edge. Under
    # the design a red roof passes every other test a red letter passes — right
    # colour, right place, because "the right place" is wherever the hidden
    # strokes happen to lie — but the roof runs on past the stroke, and the wall
    # beside a real letter is bare. See _wm_slab.
    d_parts = [cv2.distanceTransform((P == 0).astype(np.uint8), cv2.DIST_L2, 3) for P in parts]
    clear = np.ones(tint.shape, bool)
    band = np.zeros(tint.shape, bool)
    for dpart, (lo, hi) in zip(d_parts, WM_FILL_MOAT_PX):
        clear &= dpart > lo
        band |= dpart <= hi
    moat = clear & band
    moat_t = cv2.blur(tint.astype(np.float32), (3, 3)) > 0.5
    if thin is not None:
        moat_t |= thin > 0.5            # an antenna is one pixel wide and never fills a 3x3
    if _WM_DBG is not None:
        _WM_DBG.update(gate_isl=gate.copy(), body=body.copy())
    slab = gate & _dil(_wm_slab(moat, moat & moat_t), 2)
    gate &= ~slab
    if _WM_DBG is not None:
        _WM_DBG.update(slab=slab.copy())

    # place + company, piece by piece
    nn, labc, stt, _ = cv2.connectedComponentsWithStats(gate.astype(np.uint8), connectivity=8)
    sign = np.zeros(tint.shape, bool)           # on the wall, touching nothing: wall fill
    fused = np.zeros(tint.shape, bool)          # sign, but run together with other tint: LaMa
    not_sign = np.zeros(tint.shape, bool)       # sign-coloured, wrong shape: nobody's
    tight = _dil(parts[-1] > 0, 2)
    script = np.zeros(tint.shape, bool)
    if len(parts) > 1:
        # The script is drawn by hand and photographed at an angle; its real
        # underline runs thicker and longer than the template's. Held to the
        # 2px the bold letters are held to, the underline failed on its own
        # sign (2 photos) and took "st" down with it on a third.
        tight |= _dil(parts[0] > 0, WM_SCRIPT_TIGHT_PX)
        script = _dil(parts[0] > 0, reach_px) & ~_dil(parts[-1] > 0, WM_REG_ENVELOPE_PX + 2)
    tight_f = tight.astype(np.float32)
    slide = max(3, int(round(WM_FILL_SLIDE_FRAC * reg["w"])))
    for i in range(1, nn):
        if stt[i, cv2.CC_STAT_AREA] < WM_REG_MIN_SPECK_PX:
            continue
        x, y, w, h = (stt[i, cv2.CC_STAT_LEFT], stt[i, cv2.CC_STAT_TOP],
                      stt[i, cv2.CC_STAT_WIDTH], stt[i, cv2.CC_STAT_HEIGHT])
        y0, y1, x0, x1 = max(0, y - 7), min(tint.shape[0], y + h + 7), max(0, x - 7), min(tint.shape[1], x + w + 7)
        c = labc[y0:y1, x0:x1] == i
        ct = c & tint[y0:y1, x0:x1]
        nt = int(ct.sum())
        if nt < WM_REG_MIN_SPECK_PX // 2:
            continue
        shell = _dil(c, 5) & ~_dil(c, 2)
        n = int(shell.sum())
        if n < 10:
            continue
        inside = float((ct & env[y0:y1, x0:x1]).sum()) / nt
        sh_other = float((shell & other[y0:y1, x0:x1]).sum()) / n
        sh_ok = float((shell & (wall_like[y0:y1, x0:x1] | gate[y0:y1, x0:x1])).sum()) / n
        ground = shell & ~gate[y0:y1, x0:x1]           # neighbouring letters are not ground
        sh_wall = float((ground & wall_like[y0:y1, x0:x1] & ~tint[y0:y1, x0:x1]).sum()) / max(1, int(ground.sum()))
        on_strokes = float((ct & tight[y0:y1, x0:x1]).sum()) / nt
        if on_strokes < WM_FILL_ON_STROKES:
            on_strokes = max(on_strokes, _wm_best_overlap(ct, tight_f, y0, x0, slide) / nt)
        is_sign = inside >= WM_FILL_INSIDE and on_strokes >= WM_FILL_ON_STROKES_LAMA
        in_script = float((ct & script[y0:y1, x0:x1]).sum()) > 0.5 * nt
        if is_sign and not in_script and (_dil(c, 1) & slab[y0:y1, x0:x1]).any():
            # Cut from a slab, and thinner than any stroke: the slab's own rim,
            # which the walk in _wm_slab cannot see (out there the moat really
            # is bare on one side). A letter standing on a roof is stroke-wide.
            if float(cv2.distanceTransform(c.astype(np.uint8), cv2.DIST_L2, 3).max()) < 0.3 * stroke:
                is_sign = False
        clean = (is_sign and on_strokes >= WM_FILL_ON_STROKES
                 and sh_wall >= WM_FILL_WALL_CONTACT)
        if clean and tilted and sh_wall < WM_WALL_TILT_CONTACT:
            sh_wall_flat = float((ground & wall_like_flat[y0:y1, x0:x1] & ~tint[y0:y1, x0:x1]).sum()) / max(1, int(ground.sum()))
            clean = sh_wall_flat >= WM_FILL_WALL_CONTACT        # see WM_WALL_TILT_CONTACT
        if _WM_PIECE_LOG is not None:
            _WM_PIECE_LOG.append({"area": nt, "inside": inside, "on2": on_strokes, "sh_other": sh_other,
                                  "sh_ok": sh_ok, "sh_wall": sh_wall, "clean": bool(clean), "sign": bool(is_sign),
                                  "at": (int(x + w // 2), int(y + h // 2))})
        (sign if clean else fused if is_sign else not_sign)[y0:y1, x0:x1] |= c

    # Stand off from anything with substance. A sliver of off-colour tint — the
    # dark-red line JPEG leaves where a red letter meets a black roof — is not
    # filled itself, but is no reason to leave the letter beside it standing.
    not_sign |= slab
    solid = _dil(body, WM_FILL_GUARD_PX) | _dil(fused | not_sign, WM_FILL_GUARD_PX)
    keep_out = solid | other | through | car_s | _dil(twin, WM_FILL_GUARD_PX + 2)
    halo_ok = np.abs(L8 - wall_l) < WM_FILL_HALO_TOL
    # the strokes, their soft rim, and any faint dash of the same sign lying on the wall beside them
    fill = (_dil(sign, WM_FILL_HALO_PX) & (halo_ok | sign)) | (
        _dil(sign, int(round(stroke))) & halo_ok & (lik > wall_lik + 0.10))
    fill &= ~keep_out & ~below
    if reg["tint"] == "bright":
        # The dark hairline JPEG draws round a bright letter outlives the letter
        # and leaves its outline on the wall. Thin and dark is the test — a black
        # roof beside the letter is dark but not thin, and is not touched.
        hair = (cv2.morphologyEx(L8, cv2.MORPH_CLOSE, _ell(2)) - L8) > 6.0
        fill |= _dil(sign, WM_FILL_HALO_PX + 1) & hair & ~solid & ~below & ~car_s
    # Debris: specks of the sign's tint lying on the wall beside a letter that
    # is coming off — the frayed edge of the script, a flake the colour test
    # dropped. Small, and ringed by wall or by what is already being filled; a
    # speck that leans on the car is not debris.
    zone = _dil(sign, int(round(stroke)) + 2)
    cand = (faint & ~fill & ~below & ~through & ~car_s & ~_dil(body, 1) & ~fused & ~not_sign & ~twin).astype(np.uint8)
    nd, labd, std_, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    for i in np.unique(labd[zone & (cand > 0)]):
        if i == 0 or std_[i, cv2.CC_STAT_AREA] > big:
            continue
        x, y, w, h = (std_[i, cv2.CC_STAT_LEFT], std_[i, cv2.CC_STAT_TOP],
                      std_[i, cv2.CC_STAT_WIDTH], std_[i, cv2.CC_STAT_HEIGHT])
        y0, y1, x0, x1 = max(0, y - 3), min(tint.shape[0], y + h + 3), max(0, x - 3), min(tint.shape[1], x + w + 3)
        c = labd[y0:y1, x0:x1] == i
        if (c & ~zone[y0:y1, x0:x1]).any():
            continue
        rg = _dil(c, 2) & ~c
        if float((rg & (wall_like[y0:y1, x0:x1] | fill[y0:y1, x0:x1])).sum()) >= 0.8 * max(1, int(rg.sum())):
            fill[y0:y1, x0:x1] |= c
    # The sides of raised letters (WM_FILL_RIM). Those that cannot be vouched
    # for are counted as sign left standing, below, like a letter would be.
    rim_left = np.zeros(tint.shape, bool)
    if WM_FILL_RIM and reg["tint"] == "chroma" and sign.any():
        rim_px = max(3, int(round(WM_FILL_RIM_REACH * stroke)))
        rim_zone = _dil(sign, rim_px)
        kw = max(5, int(round(WM_FILL_RIM_CAR_WIDE * stroke))) | 1
        wide = cv2.morphologyEx(below.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, kw), np.uint8)) > 0
        # ...and a narrow bar of it is a letter's side only if nothing else
        # stands in it further down. Under a pillar, a post or an antenna the
        # car goes on; under a side there is wall again.
        matter = ((~halo_ok) | tint) & ~fill & ~sign
        side_bar = np.zeros(tint.shape, bool)
        nb2, labb2, stb2, _ = cv2.connectedComponentsWithStats((below & ~wide).astype(np.uint8), connectivity=8)
        for i in range(1, nb2):
            x, y, w, h = (stb2[i, cv2.CC_STAT_LEFT], stb2[i, cv2.CC_STAT_TOP],
                          stb2[i, cv2.CC_STAT_WIDTH], stb2[i, cv2.CC_STAT_HEIGHT])
            c = labb2[y:y + h, x:x + w] == i
            ink = np.nonzero((sign | fill)[:, x:x + w].any(axis=1))[0]
            if ink.size == 0:
                continue        # not under a letter at all
            # (a side runs the height of its letter, so "further down" starts
            # under the letters, a side's depth clear of them)
            y_under = int(ink.max()) + rim_px + 1 - y
            if y_under >= h:
                continue        # the letters stand on it: nothing to judge by, it stays car
            # ...and ends two strokes on: the bar runs to the bottom of the crop,
            # and the car it meets down there says nothing about its top.
            ya, yb = max(0, y_under), min(h, max(0, y_under) + int(round(2 * stroke)))
            lower = c[ya:yb, :]
            n = int(lower.sum())
            if n >= 20 and float((lower & matter[y + ya:y + yb, x:x + w]).sum()) < WM_FILL_RIM_BAR_BARE * n:
                side_bar[y:y + h, x:x + w] |= c
        cars = ((below & ~side_bar) | through | car_s | _dil(bodies, WM_FILL_GUARD_PX) | fused | not_sign
                | _dil(twin, WM_FILL_GUARD_PX + 2))
        # (`other` is tint the colour test dropped. What is left of it by now,
        # inside the design, leans on a side — which is why it failed to be
        # noise — or is the car, and then it runs on out of reach or touches it.)
        offw = ((~halo_ok) | other) & ~fill & ~cars
        bare = (halo_ok & ~cars & ~other) | fill
        nr, labr, str_, _ = cv2.connectedComponentsWithStats(offw.astype(np.uint8), connectivity=8)
        grown = fill.copy()
        if _WM_DBG is not None:
            _WM_DBG.update(rim_offw=offw.copy(), rim_zone=rim_zone.copy(), rim_cars=cars.copy(), rim_bare=bare.copy(),
                           rim_fill0=fill.copy())
        for i in np.unique(labr[_dil(fill, 1) & offw]):
            if i == 0 or str_[i, cv2.CC_STAT_AREA] < 3:
                continue
            x, y, w, h = (str_[i, cv2.CC_STAT_LEFT], str_[i, cv2.CC_STAT_TOP],
                          str_[i, cv2.CC_STAT_WIDTH], str_[i, cv2.CC_STAT_HEIGHT])
            y0, y1, x0, x1 = max(0, y - 4), min(tint.shape[0], y + h + 4), max(0, x - 4), min(tint.shape[1], x + w + 4)
            c = labr[y0:y1, x0:x1] == i
            if (c & ~rim_zone[y0:y1, x0:x1]).any():
                continue        # runs on out of the letters' reach: a rail, a lamp track, the car
            rg = _dil(c, 2) & ~c
            n = max(1, int(rg.sum()))
            standing = float((rg & bare[y0:y1, x0:x1]).sum()) / n
            if (rg & cars[y0:y1, x0:x1]).any() or standing < WM_FILL_RIM_RING:
                continue        # leans on the car: not ours to judge, and not counted
            if float(cv2.distanceTransform(c.astype(np.uint8), cv2.DIST_L2, 3).max()) > WM_FILL_RIM_THICK * stroke:
                if str_[i, cv2.CC_STAT_AREA] >= WM_REG_MIN_SPECK_PX:
                    rim_left[y0:y1, x0:x1] |= c
                continue        # as thick as a letter, on the wall, and not one of ours
            grown[y0:y1, x0:x1] |= c
        fill = grown

    # How much of the sign that is showing this takes off. What is left standing
    # is tint that stays confined to the design and stands on the wall: a letter
    # the tests above would not vouch for. Tint that runs on out of the design
    # is the car — the roof under the hidden strokes is "ink where the design
    # says ink is" too, and counting it declined every photo with a pale roof.
    took = int((tint & tight & fill).sum())
    left = np.zeros(tint.shape, bool)
    # (beside the car in the script's zone only what has the sign's own tint
    # counts: a rail kept out of the fill there is not "sign left")
    showing = np.where(car_s, reg["lik"] > WM_REG_VISIBLE, tint) & ~fill & ~through & ~below
    nl, labl, stl, _ = cv2.connectedComponentsWithStats(showing.astype(np.uint8), connectivity=8)
    for i in np.unique(labl[reach & showing]):
        if i == 0 or stl[i, cv2.CC_STAT_AREA] < WM_REG_MIN_SPECK_PX:
            continue
        x, y, w, h = (stl[i, cv2.CC_STAT_LEFT], stl[i, cv2.CC_STAT_TOP],
                      stl[i, cv2.CC_STAT_WIDTH], stl[i, cv2.CC_STAT_HEIGHT])
        y0, y1, x0, x1 = max(0, y - 4), min(tint.shape[0], y + h + 4), max(0, x - 4), min(tint.shape[1], x + w + 4)
        c = labl[y0:y1, x0:x1] == i
        if float((c & reach[y0:y1, x0:x1]).sum()) < 0.9 * stl[i, cv2.CC_STAT_AREA]:
            continue
        rg = _dil(c, 3) & ~c
        if float((rg & (wall_like[y0:y1, x0:x1] | fill[y0:y1, x0:x1])).sum()) >= 0.5 * max(1, int(rg.sum())):
            left[y0:y1, x0:x1] |= c
    # ...and the sign that shows through a gap in the car, which is left where
    # it is on purpose and is no less visible for that.
    gap_ink = _dil(seen_through, 2) & below & tint & ~fill & ~through
    if int(gap_ink.sum()) >= WM_REG_MIN_SPECK_PX:
        left |= gap_ink
    # ...and a letter the car line was drawn above by mistake. The line is an
    # estimate; a piece of tint under it that keeps to the design and has bare
    # wall most of the way round is a letter standing on the wall, and a photo
    # that goes out with an "E" left on it was not cleaned, whatever the line said.
    under = (tint & below & tight & ~fill & ~through).astype(np.uint8)
    nu, labu, stu, _ = cv2.connectedComponentsWithStats(under, connectivity=8)
    for i in range(1, nu):
        x, y, w, h = (stu[i, cv2.CC_STAT_LEFT], stu[i, cv2.CC_STAT_TOP],
                      stu[i, cv2.CC_STAT_WIDTH], stu[i, cv2.CC_STAT_HEIGHT])
        if stu[i, cv2.CC_STAT_AREA] < 0.6 * stroke * stroke or h < 1.2 * stroke:
            continue        # a strip of roof where a hidden stroke would be, not a letter
        y0, y1, x0, x1 = max(0, y - 4), min(tint.shape[0], y + h + 4), max(0, x - 4), min(tint.shape[1], x + w + 4)
        c = labu[y0:y1, x0:x1] == i
        rg = _dil(c, 3) & ~c
        if float((rg & (wall_like[y0:y1, x0:x1] | fill[y0:y1, x0:x1])).sum()) >= WM_LEFT_UNDER_WALL * max(1, int(rg.sum())):
            left[y0:y1, x0:x1] |= c
    left |= rim_left
    coverage = took / max(1.0, float(took + int(left.sum())))
    # A removal has to remove something. Coverage is a share of what was FOUND,
    # and a reading of the scene that has gone wrong finds next to nothing: a
    # photo with a roof box went out as "removed" on 64 pixels of fill and a
    # coverage of 1.000, with "ar" in red still standing beside the box, and an
    # outdoor photo with no sign on it at all was marked on its fence. So the
    # fill is also held against the design itself, at the size it was placed.
    # Over the 3,432 removals on the pickup list: the four that fill under a
    # quarter of the design (0.01, 0.09, 0.23, 0.25) are those two, a van with
    # "car" left standing whole and one with "ua" left of "uar"; from 0.28 up,
    # every one looked at took off what was showing — a sign mostly hidden
    # behind the cab has little showing, and that is not a fault.
    # (Tried first against what registration said was showing, i.e. times
    # "visible": that declined three clean removals, because a pale roof under
    # the hidden letters counts as visible ink.)
    of_design = float(fill.sum()) / max(1.0, float((reg["placed"] > 0).sum()))
    if of_design < WM_FILL_MIN_OF_DESIGN:
        coverage = min(coverage, of_design)
    # The wall the sign lights (WM_FILL_GLOW): repainted with the letters, and
    # not listened to as wall. Never counted as sign taken off — coverage is
    # about letters.
    free = halo_ok & ~keep_out & ~below & ~fused & ~not_sign & ~left
    glow = np.zeros(tint.shape, bool)
    patch = np.zeros(tint.shape, bool)
    if WM_FILL_GLOW and (reg["tint"] == "chroma" or WM_FILL_GLOW_BRIGHT) and fill.any():
        hull = cv2.morphologyEx(fill.astype(np.uint8), cv2.MORPH_CLOSE,
                                _ell(max(3, int(round(WM_FILL_GLOW_CLOSE * stroke))))) > 0
        glow_px = max(2, int(round(WM_FILL_GLOW_REACH * stroke)))
        patch = _dil(hull, glow_px)
        # This crop is a window on the photo, and nothing here sees past it. A
        # patch that ran to the window's edge would have no wall beyond it to
        # be tied to, and would end there in a straight line. It stops short —
        # except where the window's edge is the photo's own.
        (ox_, oy_), (cw_, ch_), (fw_, fh_) = reg["origin"], reg["size"], reg.get("frame", (0, 0))
        gap = glow_px + 4
        if oy_ > 0:
            patch[:gap, :] = False
        if oy_ + ch_ < fh_:
            patch[-gap:, :] = False
        if ox_ > 0:
            patch[:, :gap] = False
        if ox_ + cw_ < fw_:
            patch[:, -gap:] = False
        glow = patch & ~fill & free
    known = wall_like & ~_dil(fill | glow, 3) & (soft < 0.08) & ~_dil(other | fused | not_sign, 2)
    return fill, known, {"wall_like": wall_like, "keep_out": keep_out, "solid": solid, "sign": sign,
                         "soft": soft, "stroke": stroke, "fused": fused, "not_sign": not_sign, "other": other,
                         "coverage": coverage, "left": left, "below": below, "lik": lik,
                         "glow": glow, "free": free, "patch": patch}


def _wm_smooth_from(img, known, sigmas=(2, 4, 8, 16, 32, 64)):
    """Every pixel as a smooth blend of the KNOWN pixels only (normalised
    convolution, coarse to fine): tight where known pixels are close, falling
    back to wider and wider averages inside a hole."""
    v = img.astype(np.float32) * known[..., None].astype(np.float32)
    wk = known.astype(np.float32)
    res = None
    for sg in sorted(sigmas, reverse=True):
        num, den = cv2.GaussianBlur(v, (0, 0), sg), cv2.GaussianBlur(wk, (0, 0), sg)
        est = num / np.maximum(den, 1e-6)[..., None]
        if res is None:
            res = est
        else:
            a = np.clip(den / 0.35, 0, 1)[..., None]
            res = a * est + (1 - a) * res
    return res


def _wm_wall_fill(img, reg):
    """Replace the clean, visible part of the sign with wall.

    Returns (image, mask of what was replaced, rest). `rest` is None when the
    scene could not be read (the caller falls back to the plain registered
    mask), else {"fused", "not_sign"} as full-image masks: sign the fill would
    not vouch for, and sign-coloured matter that is not sign."""
    H, W = img.shape[:2]
    ox, oy = reg["origin"]
    h, w = reg["lik"].shape[:2]
    crop = img[oy:oy + h, ox:ox + w]
    empty = np.zeros((H, W), np.uint8)
    sp = _wm_sign_pixels(reg, crop)
    if sp is None:
        return img, empty, None
    fill, known, ctx = sp

    def full(m):
        f = np.zeros((H, W), np.uint8)
        f[oy:oy + h, ox:ox + w] = m.astype(np.uint8) * 255
        return f

    rest = {"fused": full(ctx["fused"]), "not_sign": full(ctx["not_sign"]),
            "coverage": ctx["coverage"] if fill.any() else 0.0}
    if not fill.any() or int(known.sum()) < 200:
        return img, empty, rest
    est = _wm_smooth_from(crop, known)
    # The interpolation can only be as good as "known", and a car as dark as a
    # dark wall gets into it. The wall right beside the sign bounds the answer.
    glow = ctx["glow"]
    near = known & _dil(fill | glow, int(round(2 * ctx["stroke"])))
    if int(near.sum()) >= 100:
        px = crop[near].astype(np.float32)
        med = np.median(px, axis=0)
        lim = np.maximum(6.0, 3.0 * 1.4826 * np.median(np.abs(px - med), axis=0))
        est = np.clip(est, med - lim, med + lim)
    # Grain: a perfectly smooth patch reads as a patch. Match the wall's own
    # high-frequency residual. Seeded from the pixels, so the same photo always
    # gives the same bytes — the service caches by URL and must stay idempotent.
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    resid = (g - cv2.GaussianBlur(g, (0, 0), 2.0))[known]
    sig = float(1.4826 * np.median(np.abs(resid - np.median(resid)))) if resid.size > 100 else 0.0
    rng = np.random.default_rng(zlib.crc32(np.ascontiguousarray(crop).tobytes()) & 0xFFFFFFFF)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.7)
    grain *= 0.8 * sig / max(1e-6, float(grain.std()))
    paint = fill
    if glow.any():
        # Light on the wall is a few levels; anything further from the wall
        # than that is something standing there, and stays.
        is_light = np.abs(crop.astype(np.float32) - est).max(axis=2) < WM_FILL_GLOW_TOL
        paint = fill | (glow & is_light)
        if WM_FILL_GLOW_SHADE > 0:
            # The estimate comes from outside the patch, and across a hole this
            # size it flattens the wall's own shading: the patch then shows as a
            # patch, with an edge wherever it stops short (at the car line).
            # What the wall does over distances much longer than a letter is not
            # the sign, so that much of the difference is given back — to the
            # letters too, which is what keeps them from standing out of it.
            seen = (glow & is_light) | (known & _dil(paint, int(round(2 * ctx["stroke"]))))
            wseen = seen.astype(np.float32)
            sg = WM_FILL_GLOW_SHADE * ctx["stroke"]
            num = cv2.GaussianBlur((crop.astype(np.float32) - est) * wseen[..., None], (0, 0), sg)
            den = cv2.GaussianBlur(wseen, (0, 0), sg)
            est = est + np.where(den[..., None] > 0.05, num / np.maximum(den, 1e-6)[..., None], 0.0)
        # ...and the specks the patch closes round (WM_FILL_GLOW_ISLAND_AREA).
        hole = ctx["patch"] & ~paint
        isle = np.zeros(fill.shape, bool)
        nh, labh, sth, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
        if nh > 1:
            barred = (ctx["keep_out"] | ctx["below"] | ctx["fused"] | ctx["not_sign"] | ctx["left"]
                      | _dil(~ctx["patch"], 1))
            joined = set(np.unique(labh[hole & barred]).tolist())
            st2 = ctx["stroke"] * ctx["stroke"]
            for i in range(1, nh):
                if i in joined or sth[i, cv2.CC_STAT_AREA] > WM_FILL_GLOW_ISLAND_AREA * st2:
                    continue
                x, y, w_, h_ = (sth[i, cv2.CC_STAT_LEFT], sth[i, cv2.CC_STAT_TOP],
                                sth[i, cv2.CC_STAT_WIDTH], sth[i, cv2.CC_STAT_HEIGHT])
                c = np.pad(labh[y:y + h_, x:x + w_] == i, 1)
                if float(cv2.distanceTransform(c.astype(np.uint8), cv2.DIST_L2, 3).max()) > WM_FILL_GLOW_ISLAND_THICK * ctx["stroke"]:
                    continue
                paint[y:y + h_, x:x + w_] |= c[1:-1, 1:-1]
                isle[y:y + h_, x:x + w_] |= c[1:-1, 1:-1]
        # The light does not stop at the patch's edge, so neither may the
        # patch: it is blended out, over wall only, by distance.
        reach = max(2.0, WM_FILL_GLOW_FEATHER * ctx["stroke"])
        dist = cv2.distanceTransform((~paint).astype(np.uint8), cv2.DIST_L2, 3)
        feather = np.clip(1.0 - dist / reach, 0.0, 1.0) * (ctx["free"] & is_light)
        # ...and where it has to stop — at the car line, at whatever stands in
        # it — it stops the same way, from the inside: what lies beyond is not
        # ours to match, and a patch that ends square against it is an edge
        # where there was none. The letters themselves are not let off.
        solid_px = fill | isle
        stop = cv2.distanceTransform((ctx["free"] | solid_px).astype(np.uint8), cv2.DIST_L2, 3)
        ease = np.clip(stop / max(2.0, WM_FILL_GLOW_EASE * ctx["stroke"]), 0.0, 1.0)
        alpha = np.where(solid_px, 1.0, np.where(paint, 1.0, feather) * ease)[..., None]
    else:
        feather = cv2.GaussianBlur(fill.astype(np.float32), (0, 0), 1.0) * (ctx["wall_like"] & ~ctx["keep_out"])
        alpha = np.where(fill, 1.0, feather)[..., None]
    outc = np.clip(alpha * (est + grain[..., None]) + (1 - alpha) * crop.astype(np.float32), 0, 255).astype(np.uint8)

    if reg["tint"] == "chroma":
        # JPEG stores colour at half resolution, so a stroke's red reaches a few
        # pixels past its edge — onto the wall and onto the roofline it touches.
        # Out there, repair the COLOUR only. Lightness, and with it every edge
        # of the car, is left exactly as it was.
        band = _dil(ctx["sign"], WM_FILL_CHROMA_BAND_PX) & ~paint & (ctx["soft"] > 0.05) & ~ctx["solid"]
        # Below the car line a faint fringe is colour that bled off a letter and
        # is repaired; strong tint is paint the colour of the sign and is not.
        band &= ~(ctx["below"] & (ctx["lik"] > 0.6))
        if band.any():
            lab = cv2.cvtColor(outc, cv2.COLOR_BGR2LAB).astype(np.float32)
            est_ab = cv2.cvtColor(np.clip(est, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)[:, :, 1:]
            wl = ctx["wall_like"]
            src = (~wl) & (ctx["soft"] < 0.05) & ~fill          # untinted car, to borrow its colour from
            num = cv2.GaussianBlur(lab[:, :, 1:] * src[..., None].astype(np.float32), (0, 0), 3)
            den = cv2.GaussianBlur(src.astype(np.float32), (0, 0), 3)
            on_wall, on_car = band & wl, band & ~wl & (den > 0.08)
            lab[:, :, 1:][on_wall] = est_ab[on_wall]
            lab[:, :, 1:][on_car] = (num / np.maximum(den, 1e-6)[..., None])[on_car]
            # Write back the repaired pixels ONLY. Lab is not a lossless round
            # trip for saturated colours, and converting the whole crop nudged
            # every pixel of a red car by a level or two.
            fixed = on_wall | on_car
            outc[fixed] = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)[fixed]

    out = img.copy()
    out[oy:oy + h, ox:ox + w] = outc
    return out, full(fill), rest


def remove_wordmark(img, reg):
    """Take an accepted wordmark off the photo as far as that can be done
    without a model, and say what is left for LaMa.

    Returns (image, lama_mask, filled_mask). `filled_mask` is what the wall fill
    replaced. `lama_mask` covers the letters it would not vouch for — the ones
    run together with car of their own colour — or is empty, which on a light
    wall is the usual case."""
    out, filled, rest = _wm_wall_fill(img, reg)
    none = np.zeros(img.shape[:2], np.uint8)
    reg["coverage"] = rest["coverage"] if rest else 0.0
    if rest is None or reg["coverage"] < WM_FILL_MIN_COVERAGE:
        return img, none, none          # cannot read the scene, or cannot finish the job
    if not WM_FILL_LAMA_FUSED:
        return out, none, filled
    lama = cv2.dilate(rest["fused"], _ell(WM_FILL_LAMA_GROW_PX))
    lama[cv2.dilate(rest["not_sign"], _ell(1)) > 0] = 0       # a lamp under the sign stays a lamp
    lama[filled > 0] = 0
    # A sliver left over between a filled stroke and its neighbour is not worth
    # waking the model for, and gives it nothing but an excuse to draw.
    body = cv2.morphologyEx(lama, cv2.MORPH_OPEN, _ell(1))
    nn, labc, stt, _ = cv2.connectedComponentsWithStats(body, connectivity=8)
    keep = np.zeros(body.shape, np.uint8)
    for i in range(1, nn):
        if stt[i, cv2.CC_STAT_AREA] >= WM_FILL_MIN_REST_PX:
            keep[labc == i] = 255
    lama = cv2.bitwise_and(lama, cv2.dilate(keep, _ell(2)))
    return out, lama, filled


def _watermark_stroke_mask(reg_gray):
    """Which pixels of the watermark-box crop to inpaint. Components are found
    ONCE across the whole crop (preserving true connectivity — see note above),
    then each is judged individually: components that never reach the bottom
    WM_TEXT_ZONE_FRAC strip are kept regardless of thickness (protects bold
    "Encar" glyphs, whose letters can fuse into one blob with a thickness spike
    at the junction); any component whose bounding box reaches that bottom strip
    is dropped if its peak half-thickness exceeds WM_MAX_STROKE_HALF — a real car
    edge, wherever it starts, always ends up touching that strip and gets caught."""
    RH, RW = reg_gray.shape[:2]
    area_cap = 0.30 * RW * RH
    split = int(RH * WM_TEXT_ZONE_FRAC)
    txt = _wm_text_pixels(reg_gray)
    nn, lab, stt, _ = cv2.connectedComponentsWithStats(txt)
    dist = cv2.distanceTransform(txt, cv2.DIST_L2, 3)
    keepm = np.zeros_like(txt)
    for i in range(1, nn):
        a = stt[i, cv2.CC_STAT_AREA]
        if a < 5 or a > area_cap:
            continue
        comp = lab == i
        reaches_danger_zone = (stt[i, cv2.CC_STAT_TOP] + stt[i, cv2.CC_STAT_HEIGHT]) > split
        if reaches_danger_zone and float(dist[comp].max()) > WM_MAX_STROKE_HALF:
            continue  # thick AND reaches the car-risk strip -> treat as car, drop
        keepm[comp] = 255
    return keepm


def _legacy_wordmark_mask(img, wm_box):
    """The pre-registration stroke heuristic. Only reachable if the design asset
    (assets/wm_glyph_mask.png) is missing from the build."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = wm_box
    reg_gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    keepm = _watermark_stroke_mask(reg_gray)
    if _wm_removal_is_partial(reg_gray, keepm):
        keepm = np.zeros_like(keepm)
    keepm = cv2.morphologyEx(keepm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    keepm = cv2.dilate(keepm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = keepm
    return full


def plate_mask(img, plate_box, full_plate=False):
    """Pixels of the placeholder plate to inpaint.

    full_plate=True (clean-only mode) removes the ENTIRE plate box, for a clean
    bumper. Otherwise only the white text is removed (so a pasted logo covers the
    rest). The plate box is size/shape-guarded upstream, so a full fill can't eat
    the car — and it can dilate freely."""
    H, W = img.shape[:2]
    pm = np.zeros((H, W), np.uint8)
    if not plate_box:
        return pm
    px, py, pw, ph = plate_box
    if full_plate:
        pm[py:py + ph, px:px + pw] = 255
    else:
        rs = cv2.cvtColor(img[py:py + ph, px:px + pw], cv2.COLOR_BGR2HSV)
        white = ((rs[:, :, 1] < 80) & (rs[:, :, 2] > 140)).astype(np.uint8) * 255
        pm[py:py + ph, px:px + pw] = white
    return cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=3)


# --------------------------------------------------------------------------
# Inpainting backends
# --------------------------------------------------------------------------
_LAMA = None


def _get_lama():
    global _LAMA
    if _LAMA is None:
        from iopaint.model_manager import ModelManager
        _LAMA = ModelManager(name="lama", device=os.environ.get("REBRAND_DEVICE", "cpu"))
    return _LAMA


def inpaint(img, mask, method="lama"):
    if method == "opencv":
        return cv2.inpaint(img, mask, 10, cv2.INPAINT_TELEA)
    from iopaint.schema import InpaintRequest, HDStrategy
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    req = InpaintRequest(hd_strategy=HDStrategy.CROP, hd_strategy_crop_margin=48,
                         hd_strategy_crop_trigger_size=800, hd_strategy_resize_limit=2048)
    out = _get_lama()(rgb, mask, req).astype(np.uint8)
    # iopaint returns BGR already; guard shape just in case
    return out if (out.ndim == 3 and out.shape[2] == 3) else cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


# Max per-channel deviation (from a heavily median-blurred reference) for a pixel
# to be flagged as speckle noise. See despeckle().
WM_DESPECKLE_THRESH = float(os.environ.get("REBRAND_WM_DESPECKLE_THRESH", "10"))


def despeckle(out, mask):
    """LaMa occasionally leaves faint multicoloured confetti-like noise on a flat
    studio background where the watermark used to be (seen on real photos — a
    Fiat 500 against a plain grey wall). Cleans it up: flag pixels inside `mask`
    that deviate from a heavily median-blurred version of the inpainted result,
    then fill just those with OpenCV inpainting (which draws from the surrounding
    CLEAN pixels, unlike a blur-and-replace which would just smear the same
    speckle colours around).

    Deliberately NOT dilated beyond `mask` — the watermark box can sit close to
    the car's silhouette, and reaching even slightly past the mask risks smearing
    across that edge (confirmed: an outward-dilated version blurred a visible
    blob onto a car roofline in testing). Restricting strictly to `mask` trades a
    little speckle at the mask's own edge for a hard guarantee of never touching
    the vehicle."""
    blurred = cv2.medianBlur(out, 21)
    diff = np.abs(out.astype(np.int16) - blurred.astype(np.int16)).max(axis=2)
    speckle = ((diff > WM_DESPECKLE_THRESH) & (mask > 0)).astype(np.uint8) * 255
    if not speckle.any():
        return out
    return cv2.inpaint(out, speckle, 9, cv2.INPAINT_TELEA)


# --------------------------------------------------------------------------
# Hand-painted fill
# --------------------------------------------------------------------------
# The one path where a person, not a rule, says what goes. Everything above
# decides for itself whether a patch of red is the wordmark, and declines when
# it is not sure — about one sign in five, mostly ones standing half behind the
# truck. Those photos are finished by hand: an admin paints over the sign and
# the painted area is filled from what surrounds it. No detection runs here and
# nothing is refused for not looking like a logo; the mask is the instruction.
#
# PAINT_GROW_PX: people paint to the edge of the letters, and the letters end in
# a soft red fringe a pixel or two wider than they look. Left outside the mask,
# LaMa reads that fringe as context and paints a faint ghost of the sign back.
PAINT_GROW_PX = 3
# How much of the photo round the painted area LaMa is shown. The automatic
# pass uses 48px, which is right for a number plate (a small hole in a bumper)
# and wrong here: a sign painted out in one stroke is 300-500px wide, and with
# a 48px border the model sees a thin frame of wall and no car, so it carries
# the wall straight across a roof the stroke happened to touch.
PAINT_CONTEXT_PX = 196


def fill_painted(img, mask):
    """Fill the painted part of `img` (mask > 0) from its surroundings.

    Returns a new image. Only painted pixels (grown by PAINT_GROW_PX) can
    differ from the input — the result is composited back through the mask, so
    whatever the model does to the rest of its crop never reaches the photo.

    No despeckle(): that pass flattens anything inside the mask that differs
    from a median blur, which is safe on the flat wall the automatic removal
    works on and wrong here, where a stroke may cross a roofline or a mirror
    the model has just redrawn."""
    from iopaint.schema import InpaintRequest, HDStrategy
    m = cv2.dilate((mask > 127).astype(np.uint8) * 255, _ell(PAINT_GROW_PX))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    req = InpaintRequest(hd_strategy=HDStrategy.CROP, hd_strategy_crop_margin=PAINT_CONTEXT_PX,
                         hd_strategy_crop_trigger_size=800, hd_strategy_resize_limit=2048)
    filled = _get_lama()(rgb, m, req).astype(np.uint8)
    if not (filled.ndim == 3 and filled.shape[2] == 3):
        filled = cv2.cvtColor(filled, cv2.COLOR_RGB2BGR)
    out = img.copy()
    out[m > 0] = filled[m > 0]
    return out


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def rebrand(img, logo, method="lama", paste_logo=True):
    """Return (result_bgr, info). Removes Encar marks; optionally pastes our logo.

    paste_logo=True  -> rebrand: inpaint out the marks and stamp our logo (default).
    paste_logo=False -> clean only: inpaint out the marks, leave the area bare
                        (use for neutral/white-label catalogs).

    info["watermark"] means REMOVED, not detected. It used to mean detected, and
    a caller counting it — or counting "did I get a new URL back" — was told 28
    of 28 photos were cleaned on a run where the wordmark survived on most of
    them. "watermark_detected" says a wordmark was seen, whatever became of it.
    """
    red = _red_mask(img)
    wm_box = detect_watermark_box(img, red)
    plate_box = detect_plate_box(img, red)
    info = {"watermark": False, "watermark_detected": bool(wm_box), "plate": bool(plate_box),
            "method": method, "logo": bool(paste_logo), "changed": False}

    work = img
    H, W = img.shape[:2]
    wm_mask = np.zeros((H, W), np.uint8)
    wm_rect = wm_box
    if _wm_glyph() is not False:
        # With no detection this still looks where the sign hangs (WM_REG_SCAN);
        # a detection that does not match the design is left alone — it is either
        # not the wordmark (dealer signage) or a variant this cannot place, and
        # guessing at either is how clean photos got smudged.
        reg = register_wordmark(img, wm_box)
        if reg is not None:
            info["wm_score"] = round(reg["score"], 3)
            info["wm_mscore"] = round(reg["mscore"], 3)
            info["wm_visible"] = round(reg["visible"], 3)
            info["wm_tint"] = reg["tint"]
        if wordmark_accepted(reg):
            info["watermark_detected"] = True
            wm_rect = wm_box or (reg["x"], reg["y"], reg["x"] + reg["w"], reg["y"] + reg["h"])
            if method == "opencv":
                wm_mask = _wm_registered_mask(img.shape, reg)       # no model: one mask, one pass
                info["watermark"] = bool(wm_mask.any())
            else:
                work, wm_mask, filled = remove_wordmark(img, reg)
                info["wm_coverage"] = round(reg.get("coverage", 0.0), 3)
                info["watermark"] = bool(filled.any() or wm_mask.any())
                info["wm_filled_px"] = int((filled > 0).sum())
                info["wm_inpainted_px"] = int((wm_mask > 0).sum())
    elif wm_box:
        wm_mask = _legacy_wordmark_mask(img, wm_box)
        info["watermark"] = bool(wm_mask.any())

    pmask = plate_mask(img, plate_box, full_plate=not paste_logo)
    mask = cv2.bitwise_or(wm_mask, pmask)
    if not info["watermark"] and not mask.any():
        return img, info  # nothing found, or nothing we are prepared to touch
    info["changed"] = True
    out = work
    if mask.any():
        out = inpaint(work, mask, method=method)
        out = despeckle(out, mask)

    if paste_logo:
        if plate_box:
            px, py, pw, ph = plate_box
            paste(out, logo, px + pw / 2, py + ph / 2, pw * 0.82)
        if wm_rect and info["watermark"]:
            x0, y0, x1, y1 = wm_rect
            paste(out, dark_variant(logo), (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 1.05)
    return out, info
