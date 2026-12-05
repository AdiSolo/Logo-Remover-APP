"""Regression test for wordmark removal (rebrand_core, algo v18).

    python scripts/test_wordmark_mask.py

Needs only numpy + opencv: no LaMa, no detector weights, no photos. Each scene
is synthesised, so the test states the PROPERTY rather than pinning an output.

The properties, each of which an earlier version got wrong on real photos:

  - the wordmark is a sign on the studio wall, BEHIND the car. Whatever the car
    hides is plain car and must come out of this byte-for-byte unchanged;
  - a sign half hidden by a roof is still the sign, and is still removed;
  - a sign the detector never reported is still found;
  - a car the COLOUR of the sign is still a car. The roof under a hidden letter
    is not painted over, whether it lies square across the word, cuts a letter
    at a slant, or shows only as a strip between the wall and a roof rack;
  - the script comes off even where the photo has washed the colour out of it;
  - a job that cannot be finished is not started: the photo comes back
    untouched, never half cleaned;
  - no model is asked to draw anything. The wall is repainted as wall;
  - a dealer's own lettering is not the design and is left alone.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rebrand_core as core  # noqa: E402

W, H = 1160, 696
RED, ORANGE = (60, 50, 215), (60, 140, 235)          # BGR, as the sign renders on a light wall
SILVER, WHITE = (150, 150, 150), (228, 228, 228)     # ...and on a dark one


def scene(wall, tint="red", width_frac=0.205, at=(680, 70), cars=(), sign=True, colours=None):
    """A wall with the sign on it and, optionally, car parts in front of it.
    A car part is ((x0, y0, x1, y1), colour) or ([(x, y), ...] polygon, colour).
    Returns (image, mask of sign pixels left showing, mask of car pixels, sign box)."""
    img = np.full((H, W, 3), wall, np.uint8)
    glyph = core._wm_glyph()
    parts = core._wm_glyph_parts()
    w = int(W * width_frac)
    h = int(round(glyph.shape[0] * w / glyph.shape[1]))
    showing = np.zeros((H, W), np.uint8)
    x, y = at
    if sign:
        for part, colour in zip(parts, colours or ((ORANGE, RED) if tint == "red" else (WHITE, SILVER))):
            m = cv2.resize(part, (w, h), interpolation=cv2.INTER_AREA) > 127
            img[y:y + h, x:x + w][m] = colour
            showing[y:y + h, x:x + w][m] = 255
    car_mask = np.zeros((H, W), np.uint8)
    for shape, colour in cars:
        if isinstance(shape, list):
            pts = np.array(shape, np.int32)
            cv2.fillPoly(img, [pts], colour)
            cv2.fillPoly(car_mask, [pts], 255)
        else:
            cx0, cy0, cx1, cy1 = shape
            img[cy0:cy1, cx0:cx1] = colour
            car_mask[cy0:cy1, cx0:cx1] = 255
    showing[car_mask > 0] = 0                        # the car is in FRONT of the sign
    # a real photo is a JPEG: bring the chroma bleed and ringing with it
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], cv2.IMREAD_COLOR)
    return img, showing, car_mask, (x, y, x + w, y + h)


ASKED_A_MODEL = []


def run(img, hint):
    """(placement, accepted?, image after removal)."""
    reg = core.register_wordmark(img, hint)
    if not core.wordmark_accepted(reg):
        return reg, False, img
    out, for_model, _ = core.remove_wordmark(img, reg)
    ASKED_A_MODEL.append(int((for_model > 0).sum()))
    return reg, True, out


def left_showing(out, wall, showing, tol=24):
    """Share of the visible sign still standing out from the wall."""
    diff = np.abs(out.astype(np.int16) - np.array(wall, np.int16)).max(axis=2)
    mine = showing > 0
    return float((diff[mine] > tol).mean()) if mine.any() else 0.0


def touched(img, out, where):
    return int((np.any(out != img, axis=2) & where).sum())


def inside(car, px):
    """Car pixels more than `px` in from the car's edge."""
    return cv2.erode(car, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2)) > 0


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}{'  — ' + detail if detail else ''}")
    return bool(cond)


def describe(reg):
    return (f"score {reg['score']:.2f}, occlusion-aware {reg['mscore']:.2f}, visible {reg['visible']:.0%}"
            if reg else "no placement")


# Where a car's edge runs across the letters, the row of pixels directly above
# the car is deliberately left alone (the car line's one-row margin), and two
# more where the car reads as tint (the stand-off from anything with substance).
# The scenes here are drawn with hard edges, so those rows are pure letter; in a
# photograph they are the blend between letter and roof. Over ~120 columns of
# letter that is 4% of what shows, and it is the price of never painting wall
# onto a roof — so those scenes are held to this, not to the plain 3%.
AT_A_CAR_EDGE = 0.05


def finished_or_untouched(img, out, wall, showing, limit=0.03):
    """The contract of remove_wordmark: all of it, or none of it."""
    left = left_showing(out, wall, showing)
    if out is img or np.array_equal(out, img):
        return True, "declined, photo untouched"
    return left < limit, f"{left:.1%} of the visible sign left"


def main():
    ok = True
    # How far into the car a change may reach. Not zero: JPEG bleeds the sign's
    # colour a few pixels across the car's edge, and that fringe is rightly
    # repaired. What must never happen is a change running on into the bodywork.
    fringe = core.WM_FILL_CHROMA_BAND_PX + 2

    light = (235, 235, 235)
    print("red sign, plain light wall")
    img, showing, _, box = scene(light)
    reg, acc, out = run(img, box)
    ok &= check("is recognised", acc, describe(reg))
    ok &= check("comes off the wall", left_showing(out, light, showing) < 0.01,
                f"{left_showing(out, light, showing):.1%} of it left")

    print("same photo, detector box covering only the right half (the 'car' of Encar)")
    half = (box[0] + (box[2] - box[0]) // 2, box[1] + 30, box[2] + 20, box[3] + 60)
    reg, acc, out = run(img, half)
    ok &= check("still removes the whole sign, incl. 'Trust' outside the box",
                acc and left_showing(out, light, showing) < 0.01, describe(reg))

    print("same photo, and the detector says nothing at all")
    reg, acc, out = run(img, None)
    ok &= check("is found by looking where the sign hangs", acc and left_showing(out, light, showing) < 0.01,
                describe(reg))

    print("same photo, and a removal that could only be partial")
    reg = core.register_wordmark(img, box)
    bar, core.WM_FILL_MIN_COVERAGE = core.WM_FILL_MIN_COVERAGE, 1.01
    try:
        out, for_model, filled = core.remove_wordmark(img, reg)
    finally:
        core.WM_FILL_MIN_COVERAGE = bar
    ok &= check("is not started: the photo comes back untouched",
                np.array_equal(out, img) and not for_model.any() and not filled.any())

    print("red sign whose script the photo has washed out to pale grey")
    pale = (208, 212, 216)
    wall = (250, 250, 250)
    img, showing, _, box = scene(wall, colours=(pale, RED))
    reg, acc, out = run(img, box)
    script = np.zeros((H, W), np.uint8)
    x0, y0, x1, y1 = box
    part = cv2.resize(core._wm_glyph_parts()[0], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 127
    script[y0:y1, x0:x1][part] = 255
    ok &= check("is recognised", acc, describe(reg))
    ok &= check("the script comes off with the rest", left_showing(out, wall, script, tol=12) < 0.05,
                f"{left_showing(out, wall, script, tol=12):.1%} of the script still legible")

    print("red sign with a BLACK roof in front of its lower third")
    img, showing, _, box = scene(light)
    x0, y0, x1, y1 = box
    roof = ((x0 - 120, y1 - (y1 - y0) // 3, x1 + 60, H), (25, 25, 25))
    img, showing, car, box = scene(light, cars=[roof])
    reg, acc, out = run(img, box)
    ok &= check("is recognised despite the occlusion", acc, describe(reg))
    ok &= check("what is showing comes off", left_showing(out, light, showing) < 0.02,
                f"{left_showing(out, light, showing):.1%} left")
    ok &= check("the car that hides the rest is untouched", touched(img, out, inside(car, fringe)) == 0,
                f"{touched(img, out, inside(car, fringe))} px changed inside the car")

    print("red sign with a WHITE pillar in front of its left side")
    wall = (205, 205, 210)
    pillar = ((x0 - 40, y0 + 40, x0 + (x1 - x0) // 3, H), (245, 245, 245))
    img, showing, car, box = scene(wall, cars=[pillar])
    reg, acc, out = run(img, box)
    ok &= check("is recognised despite the occlusion", acc, describe(reg))
    # the script keeps its distance from anything solid (WM_SCRIPT_CAR_GUARD_PX),
    # so the strokes of "Trust" that run up to the pillar stay — see AT_A_CAR_EDGE
    ok &= check("what is showing comes off", left_showing(out, wall, showing) < AT_A_CAR_EDGE,
                f"{left_showing(out, wall, showing):.1%} left")
    ok &= check("the pillar is untouched", touched(img, out, inside(car, fringe)) == 0,
                f"{touched(img, out, inside(car, fringe))} px changed inside the car")

    print("red sign, and a red TAIL-LIGHT where a hidden letter would be")
    lamp = ((x0 + 14, y0 + 78, x0 + 40, y0 + 130), (40, 30, 200))
    body = ((x0 - 60, y0 + 70, x0 + 70, H), (240, 240, 240))
    img, showing, car, box = scene(light, cars=[body, lamp])
    reg, acc, out = run(img, box)
    lamp_m = np.zeros((H, W), bool)
    lamp_m[lamp[0][1] + 3:lamp[0][3] - 3, lamp[0][0] + 3:lamp[0][2] - 3] = True
    ok &= check("is recognised", acc, describe(reg))
    ok &= check("the lamp is left alone", touched(img, out, lamp_m) == 0,
                f"{touched(img, out, lamp_m)} px of the lamp repainted")

    print("red sign with a RED roof square across the foot of it")
    roof = ((x0 - 120, y1 - (y1 - y0) // 4, x1 + 60, H), (55, 45, 205))
    img, showing, car, box = scene(light, cars=[roof])
    reg, acc, out = run(img, box)
    done, how = finished_or_untouched(img, out, light, showing)
    ok &= check("the roof is not painted over", touched(img, out, inside(car, 3)) == 0,
                f"{touched(img, out, inside(car, 3))} px of the roof repainted")
    ok &= check("and the sign above it is finished or left", done, how)

    print("red sign with a RED roof cutting the foot of the 'E' at a slant")
    w, h = x1 - x0, y1 - y0
    foot = y1 - int(0.10 * h)
    roof = ([(x0 - 150, foot - 3), (x0 + int(0.34 * w), foot + 9), (x0 + int(0.62 * w), y1 + 34),
             (x0 + int(0.62 * w), H), (x0 - 150, H)], (55, 45, 205))
    img, showing, car, box = scene(light, cars=[roof])
    reg, acc, out = run(img, box)
    done, how = finished_or_untouched(img, out, light, showing)
    ok &= check("is recognised", acc, describe(reg))
    ok &= check("the roof is not painted over", touched(img, out, inside(car, 3)) == 0,
                f"{touched(img, out, inside(car, 3))} px of the roof repainted")
    ok &= check("and the sign above it is finished or left", done, how)

    print("red sign with an ANTENNA standing in front of the script")
    mast = ([(x0 + int(0.16 * w), y1), (x0 + int(0.16 * w) + 2, y1), (x0 + int(0.30 * w) + 2, y0 - 30),
             (x0 + int(0.30 * w), y0 - 30)], (45, 45, 45))
    img, showing, car, box = scene(light, cars=[mast])
    reg, acc, out = run(img, box)
    lit = (out.astype(np.int16).max(axis=2) - img.astype(np.int16).max(axis=2)) > 60
    cut = int((lit & (cv2.erode(car, np.ones((1, 1), np.uint8)) > 0)).sum())
    ok &= check("is recognised", acc, describe(reg))
    ok &= check("the antenna is not painted out", cut <= 4, f"{cut} px of it turned to wall")

    dark = (28, 28, 28)
    print("white sign, dark wall")
    img, showing, _, box = scene(dark, tint="white", at=(650, 90))
    reg, acc, out = run(img, box)
    ok &= check("is recognised through the 'bright' tint", acc and reg["tint"] == "bright", describe(reg))
    ok &= check("comes off the wall", left_showing(out, dark, showing) < 0.02,
                f"{left_showing(out, dark, showing):.1%} left")

    print("white sign, dark wall, and a WHITE roof across the lower third of it")
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    roof = ((x0 - 120, y1 - h // 3, x1 + 60, H), (240, 240, 240))
    img, showing, car, box = scene(dark, tint="white", at=(650, 90), cars=[roof])
    reg, acc, out = run(img, box)
    done, how = finished_or_untouched(img, out, dark, showing, limit=AT_A_CAR_EDGE)
    ok &= check("is recognised", acc, describe(reg))
    ok &= check("NO wall is painted onto the roof", touched(img, out, inside(car, fringe)) == 0,
                f"{touched(img, out, inside(car, fringe))} px of the roof repainted")
    ok &= check("and the sign above it is finished or left", done, how)

    print("white sign, dark wall, a CREAM roof showing as a strip where the foot of the 'E' would be")
    cream, black = (215, 235, 240), (10, 10, 10)
    top = y1 - int(0.17 * h)
    cab = ((x0 - 140, top, x0 + int(0.13 * w), H), cream)                       # the roof, left of the sign
    strip = ((x0 + int(0.13 * w), top, x0 + int(0.40 * w), top + 9), cream)      # ...and what shows of it above
    rack = ((x0 + int(0.13 * w), top + 9, x1 + 60, H), black)                    # a black rack, dark as the wall
    img, showing, car, box = scene(dark, tint="white", at=(650, 90), cars=[cab, rack, strip])
    reg, acc, out = run(img, box)
    strip_m = np.zeros((H, W), bool)
    (sx0, sy0, sx1, sy1), _ = strip
    strip_m[sy0 + 2:sy1 - 2, sx0 + 2:sx1 - 2] = True
    dimmed = int((((img.astype(np.int16).max(axis=2) - out.astype(np.int16).max(axis=2)) > 60) & strip_m).sum())
    done, how = finished_or_untouched(img, out, dark, showing, limit=AT_A_CAR_EDGE)
    ok &= check("is recognised", acc, describe(reg))
    ok &= check("the strip of roof is not painted black", dimmed == 0, f"{dimmed} px of it turned to wall")
    ok &= check("and the sign above it is finished or left", done, how)

    print("dealer signage (not the design)")
    img, _, _, box = scene(light, sign=False)
    cv2.putText(img, "DEUTSCH", (690, 120), cv2.FONT_HERSHEY_DUPLEX, 1.6, (40, 40, 200), 4)
    cv2.putText(img, "AUTOWORLD", (690, 170), cv2.FONT_HERSHEY_DUPLEX, 1.6, (40, 40, 200), 4)
    for label, hint in (("where the detector fired", box), ("with no detection", None)):
        reg, acc, out = run(img, hint)
        ok &= check(f"is left alone, {label}", not acc and out is img, describe(reg))

    print("an empty wall")
    img, _, _, _ = scene(light, sign=False)
    reg, acc, out = run(img, None)
    ok &= check("gives nothing to remove", not acc, describe(reg))

    print("across every scene above")
    ok &= check("no model was asked to draw anything", not any(ASKED_A_MODEL),
                f"{sum(1 for n in ASKED_A_MODEL if n)} of {len(ASKED_A_MODEL)} removals handed pixels on")

    print("\nALL PASS" if ok else "\nFAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
