"""
Rebranding API.

Endpoints
---------
GET  /health                      -> liveness + which inpaint methods are ready
POST /rebrand                     -> clean/rebrand an image
        multipart file:  file=@car.jpg
        or JSON/form:    url=https://.../car.webp
     query params:
        method=lama|opencv        (default: lama)
        format=jpg|png            (default: jpg)
        logo=titanic|none         (default: titanic; 'none' = clean only, no logo)
        output=bytes|url          (default: bytes; 'url' hosts the result in
                                   object storage and returns {"url": ...} JSON.
                                   Idempotent per (url,method,format,logo).)
POST /inpaint                     -> fill a hand-painted area of an image
        form:  url=https://.../car.jpg     the photo
               mask=@mask.png              white where it was painted, black
                                           elsewhere; any size with the photo's
                                           proportions
        -> {"url": ...} — a NEW hosted image under manual/. The source is
           never modified. Requires hosting (STORAGE_*) configured.
POST /video                       -> start a reel render job (async)
        JSON: {"photos": [url, ...], "voice_mp3_base64": "<optional>",
               "fields": {brand, model, trim, year,
               mileage, price, price_note, fuel, transmission, body,
               site_url}}
        -> 202 {"job_id": ...}. Requires hosting (STORAGE_*) configured.
GET  /video/{job_id}              -> poll a reel render job (either kind)
        -> {"status": "queued"|"processing"|"done"|"error", "url": ..., "error": ...}
        -> 404 if unknown (e.g. the container restarted mid-render — retry)
POST /video-ai                    -> start an AI-reel assembly job (async)
        JSON: {"clips": [https url, ...], "voice_mp3_base64": "<optional>",
               "fields": {...same as /video},
               "shots": [seconds or null, ...]   (optional, one per clip),
               "callouts": [{"text", "sub", "big", "start", "end"}, ...]  (optional)}
        Each entry of clips is a short video made elsewhere or a photo (which
        gets a slow zoom); this joins them with hard cuts under our text, logo
        and end card. With "shots" each cut lands where it was asked for.
        -> 202 {"job_id": ...}, polled through GET /video/{job_id}.

Run:
    .venv-lama/bin/uvicorn api:app --host 0.0.0.0 --port 8000
"""
import base64
import hashlib
import os
import threading
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Optional, TypedDict

import cv2
import numpy as np
import urllib.request
from fastapi import BackgroundTasks, FastAPI, UploadFile, File, Form, Query, HTTPException, Header, Depends
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel

import rebrand_core as core
import video_core
import video_ai_core
import storage

app = FastAPI(title="Car Image Rebrand API", version="1.0")
LOGO = core.load_logo()

# Bump when the cleaning algorithm changes so hosted-output cache keys refresh
# (otherwise an improved result would collide with the old cached image).
# v18: the wordmark is a sign on the wall behind the car. Place the known design
# on the photo, repaint the part of it that is showing as plain wall (no model
# draws anything for it; LaMa is for the plate), stop at the car's outline, and
# take off nothing at all when the job could only be done in part.
# v19: a blank window of the map no longer scores as a perfect match (see
# WM_REG_MIN_WINDOW_VAR) — v18 was live for an hour and its hosted results must
# not be served from cache.
# v20: the placeholder plate has to say "Encar" (see PLATE_WORD_MIN). v19 took a
# mini-truck's tail-light for one on 3 of the first 68 live photos.
# v21: a weak reading of that word is refused high in the photo or with red all
# round it (see PLATE_WEAK_MIN_TOP). v20 painted out the door mirror of a red
# pickup — 1 of 1,855 plates it took on the live list, and the copy must not come
# back from cache when that truck is cleaned again.
# Also v21: the word decides (see PLATE_WORD_ODD). The shape tests that predate
# reading the word turned away about 100 real placeholders on the live pickup
# list — plates seen at an angle, and plates whose lettering is not "white" by
# the numbers. 82 of them are taken now; none of the 2,148 found before changed.
# v22: the sign comes off as a patch of wall, not as letters (see WM_FILL_GLOW).
# v21 filled the letters alone and left the wall they light or shade standing
# round them, so "Encar" stayed readable in pale grey — or as a dark smear under
# the white sign — on photos counted as clean. Every removal looks different
# under v22 and none may come back from cache.
# Also v22: the sides of raised letters come off with them (WM_FILL_RIM); the
# letter at the dim end of an unevenly lit wall is no longer left standing
# (WM_WALL_TILT — it finishes a removal, it never starts one, and a piece only
# it clears must stand free of the car: WM_WALL_TILT_CONTACT); and a "removal"
# that covers under a quarter of the design is reported as not done
# (WM_FILL_MIN_OF_DESIGN) — an outdoor photo with no sign on it was being marked
# on its fence, and a van was counted as cleaned with "car" standing whole.
# v23: a plate turned away from the camera is read with the panel pulled square
# (see PLATE_TURNED_SURE). The word is matched head-on, and 36 placeholders on
# the live pickup list — big American pickups shot from the side, on trucks
# counted logo-free — read too weakly to be taken. Also: twelve red blobs are
# tried, not six (PLATE_TRY_BLOBS), and the long plate may measure 4.32
# (PLATE_MAX_ASPECT). 47 more plates on the 6,095 originals, ten of them the
# ones filled by hand after v21; none of the 2,230 taken before changed.
# v24: a plate no red blob can give is found by its word (PLATE_ONRED_*). On a
# red truck the plate and the bumper are one blob; bronze paint passes for red;
# a plate in shadow is maroon and falls out of the mask in pieces. 18 such
# placeholders were still on the live pickup list, most of them head-on and
# large. On the 6,095 originals: those 18 more, none of the 2,277 taken before
# lost or moved.
ALGO_VERSION = os.environ.get("REBRAND_ALGO_VERSION", "24")

# Optional API-key auth: set REBRAND_API_KEY in the environment to require it.
API_KEY = os.environ.get("REBRAND_API_KEY")


def require_key(x_api_key: str = Header(None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


@app.on_event("startup")
def _preload():
    # Warm the LaMa model at boot so the first real request isn't slow.
    if os.environ.get("REBRAND_PRELOAD", "1") == "1":
        try:
            core._get_lama()
        except Exception as e:  # non-fatal; opencv method still works
            print(f"[startup] LaMa preload skipped: {e}")


def _decode(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode image")
    return img


def _fetch(url: str) -> bytes:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "rebrand-api/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"could not fetch url: {e}")


@app.get("/health")
def health():
    # algo_version is here so a deploy can be confirmed without a key: the app
    # will not start a bulk clean against a service still running the old masks.
    return {"status": "ok", "methods": ["opencv", "lama"], "default": "lama", "hosting": storage.is_configured(),
            "algo_version": ALGO_VERSION, "inpaint": True}


@app.post("/rebrand")
async def rebrand_endpoint(
    file: UploadFile = File(None),
    url: str = Form(None),
    method: str = Query("lama", pattern="^(lama|opencv)$"),
    format: str = Query("jpg", pattern="^(jpg|png)$"),
    logo: str = Query("titanic", pattern="^(titanic|none)$"),
    output: str = Query("bytes", pattern="^(bytes|url)$"),
    _auth: None = Depends(require_key),
):
    paste_logo = logo != "none"

    # Hosted output: idempotent by (source, params). On a cache hit we skip the
    # expensive inpaint entirely and return the already-stored URL.
    key = None
    if output == "url":
        if not storage.is_configured():
            raise HTTPException(status_code=503, detail="hosting not configured (set STORAGE_* env)")
        if not url:
            raise HTTPException(status_code=400, detail="output=url requires a 'url' input")
        seed = f"{url}|{method}|{format}|{logo}|v{ALGO_VERSION}"
        key = storage.make_key(seed, format)
        if storage.exists(key):
            return JSONResponse({"url": storage.public_url(key), "cached": True})

    if file is not None:
        data = await file.read()
    elif url:
        data = _fetch(url)
    else:
        raise HTTPException(status_code=400, detail="provide a 'file' upload or a 'url'")

    img = _decode(data)
    result, info = core.rebrand(img, LOGO, method=method, paste_logo=paste_logo)

    ext = ".png" if format == "png" else ".jpg"
    params = [] if format == "png" else [cv2.IMWRITE_JPEG_QUALITY, 92]
    ok, buf = cv2.imencode(ext, result, params)
    if not ok:
        raise HTTPException(status_code=500, detail="failed to encode result")
    media = "image/png" if format == "png" else "image/jpeg"

    if output == "url":
        if not info.get("changed"):
            # Nothing was removed, so there is nothing to host. Hand the caller's
            # own URL back: it then sees "unchanged" for what it is, and the photo
            # stays where a later, better pass will still find it. Hosting an
            # identical copy is what made every photo look cleaned.
            return JSONResponse({
                "url": url,
                "cached": False,
                "changed": False,
                "watermark": False,
                "watermark_detected": info.get("watermark_detected", False),
                "wm_score": info.get("wm_score"),
                "wm_mscore": info.get("wm_mscore"),
                "plate": False,
                "logo": False,
                "method": info["method"],
            })
        public = storage.upload(key, buf.tobytes(), media)
        return JSONResponse({
            "url": public,
            "cached": False,
            "changed": True,
            "watermark": info["watermark"],
            "watermark_detected": info.get("watermark_detected", False),
            "wm_score": info.get("wm_score"),
            "wm_mscore": info.get("wm_mscore"),
            "plate": info["plate"],
            "logo": info["logo"],
            "method": info["method"],
        })

    headers = {
        "X-Watermark-Replaced": str(info["watermark"]),
        "X-Plate-Replaced": str(info["plate"]),
        "X-Logo-Pasted": str(info["logo"]),
        "X-Method": info["method"],
    }
    return Response(content=buf.tobytes(), media_type=media, headers=headers)


@app.post("/detect")
async def detect_endpoint(file: UploadFile = File(None), url: str = Form(None)):
    """Diagnostic: report what would be detected, without processing."""
    data = await file.read() if file is not None else _fetch(url) if url else None
    if data is None:
        raise HTTPException(status_code=400, detail="provide a 'file' upload or a 'url'")
    img = _decode(data)
    red = core._red_mask(img)
    wm_box = core.detect_watermark_box(img, red)
    # The detector saying "a wordmark is here" and the service being willing to
    # remove it are two different decisions, and only the second one changes a
    # photo. Report both, with the score, so "why was this one left alone" can be
    # answered from production instead of guessed at.
    wordmark = None
    # No box is not the end of it: the registration also looks where the sign
    # usually hangs, which is how the signs the detector misses get found.
    reg = core.register_wordmark(img, wm_box)
    if reg is not None:
        wordmark = {
            "found_by": "detector" if wm_box else "scan",
            "score": round(reg["score"], 3),
            "mscore": round(reg["mscore"], 3),
            "visible": round(reg["visible"], 3),
            "would_remove": core.wordmark_accepted(reg),
            "accept_if": (f"score >= {core.WM_REG_MIN_SCORE} or (mscore >= {core.WM_REG_MIN_MSCORE} and "
                          f"visible >= {core.WM_REG_MIN_VISIBLE} and score >= {core.WM_REG_SCORE_FLOOR})"),
            "tint": reg["tint"],
            "box": [reg["x"], reg["y"], reg["x"] + reg["w"], reg["y"] + reg["h"]],
        }
    return JSONResponse({
        "size": {"w": img.shape[1], "h": img.shape[0]},
        "algo_version": ALGO_VERSION,
        "watermark_box": wm_box,
        "wordmark": wordmark,
        "plate_box": core.detect_plate_box(img, red),
    })


# ---------------------------------------------------------------------------
# Hand-painted fill. The automatic pass declines about one wordmark in five and
# now and then leaves a fragment; a person finishes those in the app by painting
# over what should go. This endpoint does exactly what the mask says and
# nothing else — no detection, no opinion about whether it was a logo.
#
# Hosted under its own prefix, not STORAGE_PREFIX: the app tells a hand-fixed
# photo from an automatic copy by this path alone, and that is what stops a
# later bulk run from re-cleaning the original and putting the logo back over
# someone's work. Do not move these into clean/.
# ---------------------------------------------------------------------------

MANUAL_PREFIX = "manual"
# Past this the request is not "remove a logo" any more, and LaMa asked to
# invent a third of a photo returns grey soup that someone might then save.
MANUAL_MAX_COVER = 0.30
# The mask is scaled to the photo, so it only has to have the same shape. A
# mask of a different shape was painted on a different picture.
MANUAL_ASPECT_TOLERANCE = 0.02


@app.post("/inpaint")
async def inpaint_endpoint(
    mask: UploadFile = File(...),
    url: str = Form(...),
    _auth: None = Depends(require_key),
):
    if not storage.is_configured():
        raise HTTPException(status_code=503, detail="hosting not configured (set STORAGE_* env)")
    mask_bytes = await mask.read()
    m = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise HTTPException(status_code=400, detail="could not decode mask")
    img = _decode(storage.read_public(url) or _fetch(url))
    H, W = img.shape[:2]
    if m.shape[:2] != (H, W):
        if abs(m.shape[1] / m.shape[0] - W / H) > MANUAL_ASPECT_TOLERANCE * (W / H):
            raise HTTPException(status_code=400, detail="mask does not match the image")
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    m = (m > 127).astype(np.uint8) * 255
    cover = float((m > 0).mean())
    if cover == 0:
        raise HTTPException(status_code=400, detail="empty mask")
    if cover > MANUAL_MAX_COVER:
        raise HTTPException(status_code=400, detail="mask covers too much of the image")

    result = core.fill_painted(img, m)

    # Quality 92, the same as /rebrand: most photos that reach this are already
    # one of its copies, and re-encoding a JPEG at the quality it was written
    # with leaves the untouched blocks very nearly as they were.
    ok, buf = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise HTTPException(status_code=500, detail="failed to encode result")
    seed = f"{url}|{hashlib.sha1(mask_bytes).hexdigest()}|manual"
    key = f"{MANUAL_PREFIX}/{hashlib.sha1(seed.encode('utf-8')).hexdigest()}.jpg"
    public = storage.upload(key, buf.tobytes(), "image/jpeg")
    return JSONResponse({"url": public, "size": {"w": W, "h": H}, "painted": round(cover, 4)})


# ---------------------------------------------------------------------------
# Reel generation — async job. No queue infra exists in this service (every
# other endpoint is synchronous request/response); a render takes tens of
# seconds, far too slow for one HTTP request. Given this is a low-volume,
# single-admin, on-demand feature — not a batch job — an in-memory job store
# is the simplest thing that satisfies the requirements: no new infra (no
# Redis/Celery/SQLite), and losing an in-flight job on a container restart is
# an accepted tradeoff (the caller just retries; see GET /video/{job_id}'s 404).
# ---------------------------------------------------------------------------

class VideoJob(TypedDict):
    status: Literal["queued", "processing", "done", "error"]
    url: Optional[str]
    error: Optional[str]
    created_at: float


class VideoFields(BaseModel):
    brand: str
    model: str
    trim: Optional[str] = None
    year: Optional[int] = None
    mileage: Optional[str] = None
    price: Optional[str] = None
    # Drawn under the price inside the same pill. The caller owns the wording:
    # what the price covers depends on which figure the app chose to send.
    price_note: Optional[str] = None
    fuel: Optional[str] = None
    transmission: Optional[str] = None
    body: Optional[str] = None
    site_url: Optional[str] = None


class VideoRequest(BaseModel):
    photos: list[str]
    fields: VideoFields
    # Optional narration, base64 MP3. Inline rather than a URL because the
    # audio is written for one render and discarded with it — hosting it would
    # mean a second storage lifecycle for a file nobody ever fetches twice.
    # Absent, the reel renders silent exactly as before.
    voice_mp3_base64: Optional[str] = None
    # What the narration says, carried for the log only, so a rendered reel can
    # be checked against the script without re-running the model.
    voice_script: Optional[str] = None


_VIDEO_JOBS: dict[str, VideoJob] = {}
_VIDEO_JOBS_LOCK = threading.Lock()
# Serializes reel renders against each other on this CPU-only box (does not
# also guard against a concurrent /rebrand LaMa call — accepted v1 tradeoff).
_VIDEO_SEMAPHORE = threading.Semaphore(1)
_VIDEO_JOB_TTL_SECONDS = 2 * 60 * 60


def _prune_video_jobs() -> None:
    cutoff = time.time() - _VIDEO_JOB_TTL_SECONDS
    with _VIDEO_JOBS_LOCK:
        stale = [jid for jid, job in _VIDEO_JOBS.items() if job["created_at"] < cutoff]
        for jid in stale:
            del _VIDEO_JOBS[jid]


def _run_video_job(job_id: str, photos: list[str], fields: dict, voice_b64: Optional[str] = None) -> None:
    """Runs in a background thread (Starlette's run_in_threadpool via
    BackgroundTasks — this MUST stay a plain `def`, not `async def`, or it
    would run inline on the event loop and block every other request, same
    as /rebrand's already-synchronous behaviour)."""
    with _VIDEO_JOBS_LOCK:
        _VIDEO_JOBS[job_id]["status"] = "processing"
    try:
        with _VIDEO_SEMAPHORE:
            with TemporaryDirectory(prefix=f"reel-{job_id}-") as tmp:
                voice_path = None
                if voice_b64:
                    # Undecodable audio renders a silent reel rather than
                    # failing the job: the picture is the deliverable, the
                    # voice is an enhancement to it.
                    try:
                        voice_path = Path(tmp) / "voice.mp3"
                        voice_path.write_bytes(base64.b64decode(voice_b64))
                    except Exception:
                        voice_path = None
                out_path = video_core.render_reel(photos, fields, Path(tmp), voice_path)
                data = out_path.read_bytes()
                key = storage.make_key(f"{job_id}|v{video_core.VIDEO_ALGO_VERSION}", "mp4")
                url = storage.upload(key, data, "video/mp4")
        with _VIDEO_JOBS_LOCK:
            _VIDEO_JOBS[job_id]["status"] = "done"
            _VIDEO_JOBS[job_id]["url"] = url
    except Exception as e:
        with _VIDEO_JOBS_LOCK:
            _VIDEO_JOBS[job_id]["status"] = "error"
            _VIDEO_JOBS[job_id]["error"] = str(e)[-2000:]


@app.post("/video", status_code=202)
async def start_video_endpoint(
    payload: VideoRequest,
    background_tasks: BackgroundTasks,
    _auth: None = Depends(require_key),
):
    if not storage.is_configured():
        raise HTTPException(status_code=503, detail="hosting not configured (set STORAGE_* env)")
    if len(payload.photos) < video_core.MIN_PHOTOS:
        raise HTTPException(status_code=400, detail=f"at least {video_core.MIN_PHOTOS} photos are required")

    _prune_video_jobs()
    job_id = uuid.uuid4().hex
    with _VIDEO_JOBS_LOCK:
        _VIDEO_JOBS[job_id] = {"status": "queued", "url": None, "error": None, "created_at": time.time()}
    background_tasks.add_task(
        _run_video_job, job_id, payload.photos, payload.fields.model_dump(), payload.voice_mp3_base64
    )
    return {"job_id": job_id}


@app.get("/video/{job_id}")
def video_status_endpoint(job_id: str, _auth: None = Depends(require_key)):
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job_id (lost on restart, or never existed)")
    return {"status": job["status"], "url": job["url"], "error": job["error"]}


# ---------------------------------------------------------------------------
# AI reel: the same job store, queue and poll endpoint as the slideshow reel
# above, and a different renderer. Its input is finished video clips (bought
# by the app from a video model, one per photo), not photos — see
# video_ai_core.py for why this is a module of its own.
# ---------------------------------------------------------------------------

class VideoCallout(BaseModel):
    text: str
    sub: Optional[str] = None
    big: bool = False
    # Seconds from the reel's first frame.
    start: float
    end: float


class VideoAiRequest(BaseModel):
    # Clips and photos, in the order shown. A photo is given a slow zoom.
    clips: list[str]
    fields: VideoFields
    voice_mp3_base64: Optional[str] = None
    # Carried for the log only, as in VideoRequest.
    voice_script: Optional[str] = None
    # Seconds each shot stays on screen, in the order of `clips`; None or
    # absent = the shot's own length.
    shots: Optional[list[Optional[float]]] = None
    # Text that appears as the narration says it.
    callouts: Optional[list[VideoCallout]] = None


def _run_video_ai_job(
    job_id: str,
    clips: list[str],
    fields: dict,
    voice_b64: Optional[str] = None,
    shots: Optional[list] = None,
    callouts: Optional[list[dict]] = None,
) -> None:
    """Background thread, plain `def` for the reason given at _run_video_job.
    Shares _VIDEO_SEMAPHORE with it: both are one ffmpeg encode on a CPU-only
    box, and two at once would only make each slower."""
    with _VIDEO_JOBS_LOCK:
        _VIDEO_JOBS[job_id]["status"] = "processing"
    try:
        with _VIDEO_SEMAPHORE:
            with TemporaryDirectory(prefix=f"reel-ai-{job_id}-") as tmp:
                voice_path = None
                if voice_b64:
                    try:
                        voice_path = Path(tmp) / "voice.mp3"
                        voice_path.write_bytes(base64.b64decode(voice_b64))
                    except Exception:
                        voice_path = None
                out_path = video_ai_core.render_ai_reel(clips, fields, Path(tmp), voice_path, shots, callouts)
                data = out_path.read_bytes()
                key = storage.make_key(f"{job_id}|ai{video_ai_core.AI_ALGO_VERSION}", "mp4")
                url = storage.upload(key, data, "video/mp4")
        with _VIDEO_JOBS_LOCK:
            _VIDEO_JOBS[job_id]["status"] = "done"
            _VIDEO_JOBS[job_id]["url"] = url
    except Exception as e:
        with _VIDEO_JOBS_LOCK:
            _VIDEO_JOBS[job_id]["status"] = "error"
            _VIDEO_JOBS[job_id]["error"] = str(e)[-2000:]


@app.post("/video-ai", status_code=202)
async def start_video_ai_endpoint(
    payload: VideoAiRequest,
    background_tasks: BackgroundTasks,
    _auth: None = Depends(require_key),
):
    if not storage.is_configured():
        raise HTTPException(status_code=503, detail="hosting not configured (set STORAGE_* env)")
    if len(payload.clips) < video_ai_core.MIN_CLIPS:
        raise HTTPException(status_code=400, detail=f"at least {video_ai_core.MIN_CLIPS} clip is required")
    if len(payload.clips) > video_ai_core.MAX_CLIPS:
        raise HTTPException(status_code=400, detail=f"at most {video_ai_core.MAX_CLIPS} clips")

    _prune_video_jobs()
    job_id = uuid.uuid4().hex
    with _VIDEO_JOBS_LOCK:
        _VIDEO_JOBS[job_id] = {"status": "queued", "url": None, "error": None, "created_at": time.time()}
    background_tasks.add_task(
        _run_video_ai_job, job_id, payload.clips, payload.fields.model_dump(), payload.voice_mp3_base64,
        payload.shots, [c.model_dump() for c in payload.callouts] if payload.callouts else None,
    )
    return {"job_id": job_id}
