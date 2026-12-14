"""
AI reel assembly: join short image-to-video clips into one vertical MP4.

The clips are NOT made here. The app buys them from a video model, one clip
per car photo, and sends their addresses; this module is the edit: hard cuts
between the clips, our own text and logo on top, the same end card the
slideshow reel has, and the narration if there is one.

It is a separate module on purpose. video_core.py is the slideshow reel — a
different product that is in daily use — and nothing here changes it. What is
shared is only what must look the same in both: the fonts, the logo, the end
card and the encoder settings.

A shot may also be a plain photo. It is given a slow zoom here and cut in like
any clip: a real picture costs nothing and cannot show a part the car does not
have, which a generated clip can (the first full reel drew a silver wheel on a
car whose wheels are black). So the generated clips carry the few shots where
something happens, and photos carry the quick cuts between them.

Why the text is drawn here and not asked of the video model: a model cannot be
trusted to write. The reference clip this feature was built after had the
dealer's wall sign rewritten into the car's model name by the generator. Price
and specification are facts, so they come from the listing and are painted on
by Pillow, never generated.
"""
import json
import os
import subprocess
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

import video_core
from video_core import ASSET_DIR, CANVAS, FONT_BOLD, FONT_REGULAR, ReelError

MIN_CLIPS = int(os.environ.get("VIDEO_AI_MIN_CLIPS", "1"))
# Shots, bought clips and photos together. The app caps what it BUYS on its
# own side; this only bounds one render's work.
MAX_CLIPS = int(os.environ.get("VIDEO_AI_MAX_CLIPS", "16"))
AI_ALGO_VERSION = os.environ.get("VIDEO_AI_ALGO_VERSION", "2")  # bump on template redesign

# A narration longer than the footage is met half-way: the clips are slowed, up
# to this much, and the end card holds for whatever is still left. A generated
# camera move is slow already and takes 25% more without reading as slow
# motion; past that it does.
MAX_STRETCH = float(os.environ.get("VIDEO_AI_MAX_STRETCH", "1.25"))
# The voice comes in a beat after the picture, not on the first frame.
VOICE_LEAD = float(os.environ.get("VIDEO_AI_VOICE_LEAD", "0.25"))
INTRO_FADE = 0.4

# A shot that is given its own length (so that a cut lands on a phrase of the
# narration) is played faster or slower to fit it: up to twice as fast, and no
# slower than MAX_STRETCH. What that still cannot cover holds on its last frame.
MIN_SPEED_FACTOR = float(os.environ.get("VIDEO_AI_MIN_SPEED_FACTOR", "0.5"))
# A photo used as a shot: how long without a length of its own, and how far the
# zoom travels over the shot. 12% in two seconds reads as a push, not a drift.
STILL_SECONDS = float(os.environ.get("VIDEO_AI_STILL_SECONDS", "2.5"))
STILL_ZOOM = float(os.environ.get("VIDEO_AI_STILL_ZOOM", "0.12"))

# How loud the narration is made. ElevenLabs hands the voice over at about
# -20 LUFS; the feeds play at about -14, and the reel this was built after
# measured -14.5 — so untouched, ours is the quiet one in the feed. The voice
# is only ever raised, by a bounded amount, and the peaks that the raise would
# push over are held by a limiter instead of clipping.
VOICE_TARGET_LUFS = float(os.environ.get("VIDEO_AI_VOICE_LUFS", "-14"))
VOICE_MAX_GAIN_DB = 12.0
VOICE_PEAK_LIMIT = 0.84  # about -1.5 dBFS

# Text that appears as the narration says it. It stands in the lower third,
# clear of the 420px the apps cover at the bottom.
CALLOUT_BOTTOM = 1470
CALLOUT_FADE = 0.18
MAX_CALLOUTS = 16

_FETCH_TIMEOUT = 60
_MAX_CLIP_BYTES = 80 * 1024 * 1024

# Where things may stand. A reel is watched under the app's own buttons: the
# top ~220px and the bottom ~420px of the frame are covered on Instagram and
# TikTok, and a feed preview shows only the middle 1350px (from y=285). So the
# brand row starts at 300 and everything else hangs below it, in the top third
# — which on a car photo is wall, sky or ceiling, where text costs the least.
BRAND_ROW_TOP = 300
BRAND_ROW_HEIGHT = 120
PAD = 56
LOGO_WIDTH = 216
LOGO_PLATE_PAD = 26


def _download(url: str, dest: Path) -> bool:
    """One clip to disk. https only, and bounded: this address comes from a
    request body, and a video model's file is a few MB, never hundreds."""
    if not url.lower().startswith("https://"):
        return False
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "rebrand-api/1.0"})
        with urllib.request.urlopen(req, timeout=_FETCH_TIMEOUT) as r:
            total = 0
            with open(dest, "wb") as f:
                while True:
                    chunk = r.read(1024 * 256)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > _MAX_CLIP_BYTES:
                        return False
                    f.write(chunk)
        return total > 0
    except Exception:
        return False


_IMAGE_FORMATS = ("image2", "jpeg_pipe", "png_pipe", "webp_pipe")
_IMAGE_CODECS = ("mjpeg", "png", "webp")


def _probe_clip(path: Path) -> dict | None:
    """Duration and frame rate of a clip's picture, or None if it has none —
    which is also what an HTML error page saved as .mp4 answers. A photo
    answers {"kind": "image"}: ffprobe gives a JPEG a duration of one frame,
    so it is told apart by what it is, not by how long it runs."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,width,height,r_frame_rate:format=duration,format_name",
             "-of", "json", str(path)],
            capture_output=True, timeout=30,
        )
        if result.returncode != 0:
            return None
        data = json.loads(result.stdout.decode() or "{}")
        stream = (data.get("streams") or [None])[0]
        if not stream:
            return None
        fmt = data.get("format") or {}
        names = str(fmt.get("format_name") or "").split(",")
        if any(n in _IMAGE_FORMATS for n in names) and stream.get("codec_name") in _IMAGE_CODECS:
            return {"kind": "image", "width": stream.get("width"), "height": stream.get("height")}
        duration = float(fmt.get("duration") or 0)
        if duration <= 0:
            return None
        num, _, den = str(stream.get("r_frame_rate") or "0/1").partition("/")
        fps = float(num) / float(den or 1) if float(den or 1) else 0.0
        return {"kind": "video", "duration": duration, "fps": fps,
                "width": stream.get("width"), "height": stream.get("height")}
    except Exception:
        return None


def _still_to_clip(src: Path, dest: Path, seconds: float, fps: int, zoom_out: bool) -> bool:
    """A photo as a shot: `seconds` of slow zoom, at the reel's size and rate.

    The photo is opened by Pillow and handed to ffmpeg as a PNG at twice the
    canvas. Twice, because zoompan places its window on whole pixels: at canvas
    size a slow zoom visibly steps, at twice the size a step is half a pixel of
    the result. By Pillow, because the photo arrives without a file extension
    (Encar's CDN answers WebP to an address that ends in .jpg) and ffmpeg's
    looping image reader chooses its decoder by extension."""
    cw, ch = CANVAS
    big = (cw * 2, ch * 2)
    frame = dest.with_suffix(".still.png")
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            ImageOps.fit(im, big, Image.LANCZOS, centering=(0.5, 0.5)).save(frame, compress_level=1)
    except Exception:
        return False
    frames = max(2, round(seconds * fps))
    travel = f"{STILL_ZOOM:.4f}*on/{frames - 1}"
    zoom = f"1+{STILL_ZOOM:.4f}-{travel}" if zoom_out else f"1+{travel}"
    graph = (
        f"zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={cw}x{ch}:fps={fps},"
        "setsar=1,format=yuv420p"
    )
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-loop", "1", "-framerate", str(fps), "-i", str(frame),
             "-vf", graph, "-frames:v", str(frames),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-an", str(dest)],
            capture_output=True, timeout=180,
        )
        return result.returncode == 0 and dest.exists() and dest.stat().st_size > 0
    except Exception:
        return False
    finally:
        frame.unlink(missing_ok=True)


def _output_fps(clips: list[dict]) -> int:
    """The clips' own rate when it is a normal one. Video models answer at 24;
    forcing 30 would repeat every fourth frame, which is a stutter on exactly
    the kind of slow camera move these clips are."""
    rate = round(clips[0]["fps"]) if clips else 0
    return rate if rate in (24, 25, 30) else 30


def _scrim(height: int, top_alpha: int) -> Image.Image:
    """Dark at the top edge, clear at `height` — so white text stays readable
    over a bright wall without a hard-edged bar across the picture."""
    cw, ch = CANVAS
    column = Image.new("L", (1, ch), 0)
    px = column.load()
    for y in range(min(height, ch)):
        t = 1 - y / height
        px[0, y] = int(top_alpha * t * t * (3 - 2 * t))  # smoothstep, no visible band
    alpha = column.resize((cw, ch))
    layer = Image.new("RGBA", CANVAS, (0, 0, 0, 255))
    layer.putalpha(alpha)
    return layer


def _render_brand_overlay(fields: dict) -> Image.Image:
    """What stays on for the whole reel: our logo and the price.

    The price is the one thing a viewer with the sound off must still get, and
    most reels are watched with the sound off — so it does not leave with the
    title.

    Drawn on a clear layer that goes on LAST. With a scrim of its own, or under
    the title's scrim, the pill and the logo were dimmed for the first clip and
    then jumped brighter at the cut — seen on the first test render."""
    cw, _ = CANVAS
    overlay = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    plate_h = 108
    price_text = str(fields.get("price") or "")
    note_text = str(fields.get("price_note") or "")
    if price_text:
        price_font = ImageFont.truetype(FONT_BOLD, 50)
        tb = draw.textbbox((0, 0), price_text, font=price_font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]

        # Same rule as the slideshow reel: the note is the long line, so it is
        # the one that shrinks until the pill clears the logo.
        note_gap, note_size, nb, note_font = 12, 28, None, None
        if note_text:
            logo_limit = PAD + LOGO_WIDTH + 2 * LOGO_PLATE_PAD + 28
            while True:
                note_font = ImageFont.truetype(FONT_REGULAR, note_size)
                nb = draw.textbbox((0, 0), note_text, font=note_font)
                if cw - (max(tw, nb[2] - nb[0]) + 64) - 40 >= logo_limit or note_size <= 18:
                    break
                note_size -= 2

        note_w = (nb[2] - nb[0]) if nb else 0
        note_h = (nb[3] - nb[1]) if nb else 0
        pill_w = max(tw, note_w) + 64
        pill_h = th + 44 + ((note_gap + note_h) if nb else 0)
        px0 = cw - pill_w - 40
        py0 = BRAND_ROW_TOP + (BRAND_ROW_HEIGHT - pill_h) // 2
        # Radius kept a couple of px under a full cap: Pillow 9.5's
        # rounded_rectangle fails on the exact boundary (see video_core).
        radius = max(1, min(pill_h // 2 - 2, 38))
        draw.rounded_rectangle([px0, py0, px0 + pill_w, py0 + pill_h], radius=radius, fill=(20, 110, 90, 240))
        draw.text((px0 + 32, py0 + 22 - tb[1]), price_text, font=price_font, fill=(255, 255, 255, 255))
        if nb:
            draw.text((px0 + 32, py0 + 22 + th + note_gap - nb[1]), note_text, font=note_font, fill=(226, 242, 236, 255))
        plate_h = pill_h

    # The logo is red and blue, drawn for a light page or the end card's dark
    # one; straight onto footage it sank into an orange wall. So it gets the
    # end card's own colour as a plate, the height of the price pill beside it.
    logo_path = os.path.join(ASSET_DIR, "autoco-logo.png")
    if os.path.exists(logo_path):
        logo = Image.open(logo_path).convert("RGBA")
        logo_h = int(logo.height * (LOGO_WIDTH / logo.width))
        logo = logo.resize((LOGO_WIDTH, logo_h), Image.LANCZOS)
        plate_w = LOGO_WIDTH + 2 * LOGO_PLATE_PAD
        py0 = BRAND_ROW_TOP + (BRAND_ROW_HEIGHT - plate_h) // 2
        draw.rounded_rectangle(
            [PAD, py0, PAD + plate_w, py0 + plate_h],
            radius=max(1, min(plate_h // 2 - 2, 38)), fill=(12, 14, 20, 232),
        )
        overlay.alpha_composite(logo, (PAD + LOGO_PLATE_PAD, py0 + (plate_h - logo_h) // 2))

    return overlay


def _render_intro_overlay(fields: dict) -> Image.Image:
    """What the first clip carries and the rest do not: which car this is.

    Shown once and taken off, because eight clips of the same three lines is a
    caption nobody asked for, and the footage is what was paid for."""
    cw, _ = CANVAS
    overlay = _scrim(1040, 150)
    draw = ImageDraw.Draw(overlay)

    title_font = ImageFont.truetype(FONT_BOLD, 72)
    trim_font = ImageFont.truetype(FONT_REGULAR, 38)
    spec_font = ImageFont.truetype(FONT_REGULAR, 38)
    max_text_width = cw - 2 * PAD
    shadow = (0, 0, 0, 150)

    def put(xy, text, font, fill):
        # A soft drop under each line: the scrim carries most of the contrast,
        # this carries the rest where the wall behind is white.
        draw.text((xy[0] + 2, xy[1] + 3), text, font=font, fill=shadow)
        draw.text(xy, text, font=font, fill=fill)

    y = BRAND_ROW_TOP + BRAND_ROW_HEIGHT + 44
    title = f"{fields.get('brand') or ''} {fields.get('model') or ''}".strip()
    for line in video_core._wrap_words(draw, title, title_font, max_text_width):
        put((PAD, y), line, title_font, (255, 255, 255, 255))
        y += 90
    if fields.get("trim"):
        for line in video_core._wrap_words(draw, str(fields["trim"]), trim_font, max_text_width)[:2]:
            put((PAD, y), line, trim_font, (236, 236, 236, 255))
            y += 50
        y += 6

    spec_parts = [str(p) for p in (fields.get(k) for k in ("year", "mileage", "fuel", "transmission", "body")) if p]
    for line in video_core._wrap_parts(draw, spec_parts, " · ", spec_font, max_text_width):
        put((PAD, y), line, spec_font, (228, 228, 228, 255))
        y += 50

    return overlay


def _voice_gain_db(voice_path: Path) -> float:
    """Decibels to raise the narration by to reach VOICE_TARGET_LUFS; 0 when it
    is already there, or when it cannot be measured — an unmeasured voice is
    left as it came, not guessed at."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", str(voice_path), "-af", "ebur128", "-vn", "-f", "null", "-"],
            capture_output=True, timeout=60,
        )
        summary = result.stderr.decode(errors="replace").rsplit("Summary:", 1)
        if result.returncode != 0 or len(summary) < 2:
            return 0.0
        for line in summary[1].splitlines():
            line = line.strip()
            if line.startswith("I:"):
                measured = float(line.split()[1])
                if measured < -60:  # silence reads as -70
                    return 0.0
                return max(0.0, min(VOICE_MAX_GAIN_DB, VOICE_TARGET_LUFS - measured))
    except Exception:
        pass
    return 0.0


def _render_callout(text: str, sub: str = "", big: bool = False) -> Image.Image:
    """One line of text on a dark plate in the lower third, with an optional
    smaller line under it. Painted from the listing, like every other word on
    the reel — the narration says it, this shows it to a viewer with the sound
    off."""
    cw, _ = CANVAS
    layer = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    pad_x, pad_y, bar_w, bar_gap, line_gap = 34, 26, 8, 22, (24 if big else 14)
    max_text = cw - 2 * PAD - 2 * pad_x - bar_w - bar_gap

    def fitted(value: str, path: str, size: int, floor: int):
        while True:
            font = ImageFont.truetype(path, size)
            box = draw.textbbox((0, 0), value, font=font)
            if box[2] - box[0] <= max_text or size <= floor:
                return font, box
            size -= 4

    font, tb = fitted(text, FONT_BOLD, 108 if big else 62, 40)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    sub_font = sb = None
    if sub:
        sub_font, sb = fitted(sub, FONT_REGULAR, 36, 24)
    sw = (sb[2] - sb[0]) if sb else 0
    sh = (sb[3] - sb[1]) if sb else 0

    plate_w = min(cw - 2 * PAD, max(tw, sw) + 2 * pad_x + bar_w + bar_gap)
    plate_h = th + 2 * pad_y + ((line_gap + sh) if sb else 0)
    x0, y1 = PAD, CALLOUT_BOTTOM
    y0 = y1 - plate_h
    draw.rounded_rectangle([x0, y0, x0 + plate_w, y1], radius=max(1, min(plate_h // 2 - 2, 26)), fill=(12, 14, 20, 228))
    # The price pill's green, as a bar: it ties the line to the price above it.
    draw.rounded_rectangle([x0 + pad_x, y0 + pad_y, x0 + pad_x + bar_w, y1 - pad_y], radius=3, fill=(20, 110, 90, 255))
    tx = x0 + pad_x + bar_w + bar_gap
    draw.text((tx, y0 + pad_y - tb[1]), text, font=font, fill=(255, 255, 255, 255))
    if sb:
        draw.text((tx, y0 + pad_y + th + line_gap - sb[1]), sub, font=sub_font, fill=(226, 242, 236, 255))
    return layer


def _run_ffmpeg(
    clip_paths: list[Path],
    clips: list[dict],
    scrim_path: Path,
    brand_path: Path,
    intro_path: Path,
    outro_path: Path,
    out_path: Path,
    voice_path: Path | None,
    callouts: list[dict] | None = None,
) -> None:
    n = len(clip_paths)
    fps = _output_fps(clips)
    footage = sum(c["duration"] for c in clips)
    # Shots with a length of their own are cut to the narration by whoever
    # sent them, so they are not stretched as a block to fit it.
    timed = any(c.get("seconds") for c in clips)

    voice_seconds = None
    if voice_path is not None:
        voice_seconds = video_core._probe_duration(voice_path)
        if voice_seconds is None:
            voice_path = None  # unreadable audio: a silent reel, not a failed one

    stretch = 1.0
    spoken = None
    if voice_seconds is not None:
        spoken = VOICE_LEAD + voice_seconds + video_core.VOICE_TAIL
        if not timed:
            stretch = min(MAX_STRETCH, max(1.0, spoken / footage))
    # How long each shot is on screen, and how its own footage is made to fit.
    shown = [float(c.get("seconds") or 0) or c["duration"] * stretch for c in clips]
    factors = [min(MAX_STRETCH, max(MIN_SPEED_FACTOR, shown[i] / clips[i]["duration"])) for i in range(n)]
    main_seconds = sum(shown)
    outro_seconds = video_core.OUTRO_DUR
    if spoken is not None:
        # -t only ever cuts, so whatever the footage still cannot cover the end
        # card holds for. The last word must never be the thing cut off.
        outro_seconds = max(video_core.OUTRO_DUR, spoken - main_seconds)
    total_seconds = main_seconds + outro_seconds
    intro_seconds = shown[0]

    # Text timed to the narration. Kept inside the footage, and dropped when
    # too short to read.
    shown_callouts = []
    for c in (callouts or [])[:MAX_CALLOUTS]:
        try:
            start = max(0.0, float(c.get("start") or 0))
            end = min(float(c.get("end") or 0), main_seconds - 0.05)
        except (TypeError, ValueError):
            continue
        if c.get("path") and end - start >= 0.5:
            shown_callouts.append({"path": c["path"], "start": start, "end": end})

    cmd = ["ffmpeg", "-y"]
    for p in clip_paths:
        cmd += ["-i", str(p)]
    cmd += ["-i", str(scrim_path)]  # input n: the light top scrim, a single still
    cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{intro_seconds:.3f}", "-i", str(intro_path)]  # n+1
    cmd += ["-i", str(brand_path)]  # n+2: logo + price, a single still
    cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{outro_seconds:.3f}", "-i", str(outro_path)]  # n+3
    audio_idx = n + 4
    if voice_path is not None:
        cmd += ["-i", str(voice_path)]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
    callout_idx = n + 5
    for c in shown_callouts:
        cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{c['end'] - c['start']:.3f}", "-i", str(c["path"])]

    cw, ch = CANVAS
    parts = []
    for i in range(n):
        # Cover, not contain: the clip is already vertical (the app sends the
        # model a 9:16 frame), so this is a plain upscale. A clip that came
        # back another shape is cropped to fill rather than letterboxed.
        # Fitted to its length by speed; a shot that is still short after the
        # most it may be slowed holds its last frame, and one that runs over is
        # cut — so every cut stays where the narration needs it.
        hold = shown[i] - clips[i]["duration"] * factors[i]
        pad = f"tpad=stop_mode=clone:stop_duration={hold:.3f}," if hold > 1.0 / fps else ""
        parts.append(
            f"[{i}:v]scale={cw}:{ch}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={cw}:{ch},setsar=1,setpts=(PTS-STARTPTS)*{factors[i]:.5f},fps={fps},"
            f"{pad}trim=duration={shown[i]:.3f},setpts=PTS-STARTPTS,format=yuv420p[c{i}]"
        )
    parts.append("".join(f"[c{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[cut]")
    # Three layers, bottom to top: a light scrim for the whole reel, the title
    # with its deeper scrim for the first clip, then logo and price, which
    # nothing may dim. A still input is repeated by overlay for as long as the
    # footage runs, which is exactly "on for the whole reel".
    parts.append(f"[cut][{n}:v]overlay=0:0[shaded]")
    fade_out_at = max(0.0, intro_seconds - INTRO_FADE - 0.05)
    parts.append(
        f"[{n + 1}:v]format=rgba,fade=t=in:st=0:d=0.3:alpha=1,"
        f"fade=t=out:st={fade_out_at:.3f}:d={INTRO_FADE}:alpha=1[intro]"
    )
    parts.append("[shaded][intro]overlay=0:0:eof_action=pass[titled]")
    # Each line fades in while rising a little, and fades out before the next.
    last = "titled"
    for k, c in enumerate(shown_callouts):
        length = c["end"] - c["start"]
        parts.append(
            f"[{callout_idx + k}:v]format=rgba,fade=t=in:st=0:d={CALLOUT_FADE}:alpha=1,"
            f"fade=t=out:st={max(0.0, length - CALLOUT_FADE):.3f}:d={CALLOUT_FADE}:alpha=1,"
            f"setpts=PTS-STARTPTS+{c['start']:.3f}/TB[co{k}]"
        )
        rise = f"36*pow(max(0,1-(t-{c['start']:.3f})/0.22),2)"
        parts.append(
            f"[{last}][co{k}]overlay=x=0:y='{rise}':eof_action=pass:"
            f"enable='between(t,{c['start']:.3f},{c['end']:.3f})'[t{k}]"
        )
        last = f"t{k}"
    parts.append(f"[{last}][{n + 2}:v]overlay=0:0[main]")
    parts.append(f"[{n + 3}:v]fps={fps},setsar=1,format=yuv420p[outro]")
    parts.append("[main][outro]concat=n=2:v=1:a=0[vout]")
    if voice_path is not None:
        lead_ms = int(VOICE_LEAD * 1000)
        gain = _voice_gain_db(voice_path)
        louder = (
            f"volume={gain:.2f}dB,alimiter=limit={VOICE_PEAK_LIMIT}:attack=5:release=60:level=disabled,"
            if gain >= 0.5 else ""
        )
        parts.append(f"[{audio_idx}:a]{louder}adelay={lead_ms}:all=1,apad[aout]")

    cmd += [
        "-filter_complex", ";\n".join(parts),
        "-map", "[vout]",
        "-map", "[aout]" if voice_path is not None else f"{audio_idx}:a",
        "-t", f"{total_seconds:.3f}",
        # Same container and codec choices as the slideshow reel; the rate
        # control is the difference. Generated footage moves in every pixel,
        # so it is given a quality target and a ceiling rather than the
        # encoder's default, which is tuned for a slideshow's still frames.
        "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p", "-r", str(fps),
        "-preset", "fast", "-crf", "20", "-maxrate", "12M", "-bufsize", "24M",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
        str(out_path),
    ]

    result = subprocess.run(cmd, capture_output=True, timeout=600)
    if result.returncode != 0:
        raise ReelError(result.stderr.decode(errors="replace")[-2000:])


def render_ai_reel(
    clip_urls: list[str],
    fields: dict,
    workdir: Path,
    voice_path: Path | None = None,
    shots: list | None = None,
    callouts: list[dict] | None = None,
) -> Path:
    """Download the shots, cut them together under our overlays, render the
    MP4 into workdir and return its path. Raises ReelError on any failure that
    leaves nothing worth posting.

    `clip_urls` may name clips and photos, in the order they are shown.
    `shots`, when given, is the seconds each one stays on screen (None = its
    own length); `callouts` is text with the second it appears and leaves,
    {"text", "sub", "big", "start", "end"}, counted from the reel's first frame.

    A shot that will not download or cannot be read is left out and the reel is
    made from the rest, in order: each clip was paid for separately, and one
    dead link should not cost the other seven. Its time goes to the shot before
    it, so the cuts after it still land where the narration expects them."""
    workdir.mkdir(parents=True, exist_ok=True)
    wanted = list(shots or [])

    found: list[dict] = []
    lost = 0.0
    for i, url in enumerate(clip_urls[:MAX_CLIPS]):
        try:
            seconds = float(wanted[i]) if i < len(wanted) and wanted[i] else 0.0
        except (TypeError, ValueError):
            seconds = 0.0
        src = workdir / f"shot_{i:02d}"
        info = _probe_clip(src) if _download(url, src) else None
        if info is None:
            if found and found[-1]["seconds"]:
                found[-1]["seconds"] += seconds
            else:
                lost += seconds
            continue
        found.append({"index": i, "src": src, "info": info, "seconds": seconds + lost if seconds else 0.0})
        lost = 0.0

    fps = _output_fps([f["info"] for f in found if f["info"]["kind"] == "video"])
    clip_paths: list[Path] = []
    clips: list[dict] = []
    stills = 0
    for f in found:
        dest = workdir / f"clip_{f['index']:02d}.mp4"
        if f["info"]["kind"] == "image":
            length = f["seconds"] or STILL_SECONDS
            made = _still_to_clip(f["src"], dest, length, fps, zoom_out=stills % 2 == 1)
            info = _probe_clip(dest) if made else None
            stills += 1
            if info is None:
                # A photo that would not render gives its time to the shot before.
                if clips and clips[-1].get("seconds"):
                    clips[-1]["seconds"] += f["seconds"]
                continue
        else:
            f["src"].rename(dest)
            info = f["info"]
        clip_paths.append(dest)
        clips.append({**info, "seconds": f["seconds"]})

    if len(clip_paths) < MIN_CLIPS:
        raise ReelError(f"only {len(clip_paths)} of {len(clip_urls[:MAX_CLIPS])} clips could be read (need >= {MIN_CLIPS})")

    scrim_path = workdir / "scrim.png"
    _scrim(620, 110).save(scrim_path)
    brand_path = workdir / "brand.png"
    _render_brand_overlay(fields).save(brand_path)
    intro_path = workdir / "intro.png"
    _render_intro_overlay(fields).save(intro_path)
    outro_path = workdir / "outro.jpg"
    video_core._render_outro_frame().save(outro_path, quality=90)

    drawn: list[dict] = []
    for k, c in enumerate((callouts or [])[:MAX_CALLOUTS]):
        text = str((c or {}).get("text") or "").strip()
        if not text:
            continue
        path = workdir / f"callout_{k:02d}.png"
        _render_callout(text, str(c.get("sub") or "").strip(), bool(c.get("big"))).save(path)
        drawn.append({"path": path, "start": c.get("start"), "end": c.get("end")})

    out_path = workdir / "reel-ai.mp4"
    _run_ffmpeg(clip_paths, clips, scrim_path, brand_path, intro_path, outro_path, out_path, voice_path, drawn)
    return out_path
