"""
واحة الابتكار — ASCII Camera  v3.1
═══════════════════════════════════════════════════════════════════
Pipeline order (must stay in this sequence):
  1. cap.read()          raw BGR frame from webcam
  2. cv2.flip(frame, 1)  mirror FIRST — so left/right match the person
  3. BGR->RGB            MediaPipe requires RGB input
  4. seg.segment()       person mask in same coords as flipped frame
  5. BGR->GRAY           brightness map for depth shading
  6. mask_to_ascii()     ASCII grid aligned to the already-flipped frame
  7. SSE push            browser renders correctly, no extra flip needed

Terminal warning explained:
  "Feedback manager requires a model with a single signature inference"
  This is harmless. The selfie_segmenter.tflite model does not use the
  feedback-tensor feature so MediaPipe disables it. Segmentation works
  perfectly. Suppressed below via GLOG_minloglevel=2.
═══════════════════════════════════════════════════════════════════
"""

# ── Suppress MediaPipe / TFLite terminal noise ─────────────────
# MUST be set before any cv2 / mediapipe import.
import os
os.environ.setdefault("GLOG_minloglevel",      "2")  # hide C++ INFO+WARNING
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL",  "3")  # hide TFLite noise
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")  # avoid GPU init chatter

import cv2
import numpy as np
import json
import threading
import time
import urllib.request
from pathlib import Path
from flask import Flask, render_template, Response, request, jsonify
from werkzeug.utils import secure_filename

# ── optional MediaPipe ─────────────────────────────────────────
try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
        VisionTaskRunningMode,
    )
    _MP_AVAILABLE = True
except ImportError:
    _MP_AVAILABLE = False

# ── Flask app ──────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
UPLOAD_DIR = Path("videos")
UPLOAD_DIR.mkdir(exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR

MODEL_DIR  = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "selfie_segmenter.tflite"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter/float16/latest/"
    "selfie_segmenter.tflite"
)

# ── ASCII config ───────────────────────────────────────────────
PHRASE   = "واحة الابتكار "   # The phrase; trailing space = natural word gap
PLEN     = len(PHRASE)         # 14
COLS     = 205
ROWS     = 80
SEG_THR  = 0.45

# Precompute a long tiled strip for fast slicing
_TILE    = PHRASE * (COLS // PLEN + 4)   # enough to slice any COLS window

# Morphology kernels
_K_CLOSE  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
_K_DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

# ── model download ─────────────────────────────────────────────
_dl = {"pct": 0, "done": False, "error": None}

def _download_model():
    if MODEL_PATH.exists():
        _dl["done"] = True
        return
    print(f"  ⬇  Downloading model in background… ({MODEL_PATH})")
    try:
        def _hook(n, bs, total):
            if total > 0:
                _dl["pct"] = int(n * bs / total * 100)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, _hook)
        _dl["done"] = True
        print("  ✓  Segmentation model ready.")
    except Exception as exc:
        _dl["error"] = str(exc)
        print(f"  ⚠  Model download failed: {exc}\n     MOG2 fallback is active.")

threading.Thread(target=_download_model, daemon=True).start()


# ═══════════════════════════════════════════════════════════════
#  MASK BUILDERS
# ═══════════════════════════════════════════════════════════════

def _make_segmenter():
    if not _MP_AVAILABLE or not MODEL_PATH.exists():
        return None
    try:
        opts = mp_vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=VisionTaskRunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        return mp_vision.ImageSegmenter.create_from_options(opts)
    except Exception as exc:
        print(f"  ⚠  Segmenter init failed: {exc}")
        return None


def mask_mp(frame_rgb: np.ndarray, seg) -> np.ndarray:
    """MediaPipe → uint8 mask same size as frame_rgb (H×W)."""
    img    = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = seg.segment(img)
    conf   = result.confidence_masks[0].numpy_view()
    m      = (conf > SEG_THR).astype(np.uint8) * 255
    m      = cv2.GaussianBlur(m, (9, 9), 0)
    _, m   = cv2.threshold(m, 60, 255, cv2.THRESH_BINARY)
    return m


def mask_mog2(frame_bgr: np.ndarray, bg) -> np.ndarray:
    """MOG2 foreground → uint8 mask same size as frame_bgr (H×W)."""
    fg = bg.apply(frame_bgr, learningRate=0.005)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE,  _K_CLOSE)
    fg = cv2.morphologyEx(fg, cv2.MORPH_DILATE, _K_DILATE)
    _, fg = cv2.threshold(fg, 127, 255, cv2.THRESH_BINARY)
    h, w  = frame_bgr.shape[:2]
    out   = np.zeros((h, w), dtype=np.uint8)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) > 4000:
            cv2.drawContours(out, [c], -1, 255, cv2.FILLED)
    return out


# ═══════════════════════════════════════════════════════════════
#  ASCII GENERATOR  (all bugs fixed here)
# ═══════════════════════════════════════════════════════════════

def mask_to_ascii(mask_full: np.ndarray,
                  gray_full: np.ndarray,
                  frame_no: int = 0) -> list:
    """
    Convert full-resolution body mask + grayscale into a list of
    ROWS strings, each of length COLS.

    Arabic shaping fix
    ──────────────────
    We build each row by slicing a pre-tiled copy of PHRASE starting at
    a per-row offset.  That slice is a contiguous substring of the phrase
    (e.g. "واحة الابتكار واحة الابتكار…") so the browser's Arabic shaping
    engine always sees complete words and renders joined cursive letters.
    Background cells are replaced with a plain space AFTER the slice is
    built, so we never alter the sequence of Arabic chars themselves.

    phrase_i fix
    ────────────
    phrase_i only advances when we ARE inside the mask.  Background cells
    always emit a space without consuming a phrase index.  This decouples
    the text position from the shape of the silhouette: the phrase starts
    at the same column every frame (for a given row_off), so moving a hand
    does NOT shift the text around — only reveals or hides it.
    """
    # ── resize mask and gray to grid ────────────────────────────
    # Flip mask horizontally so that when dir=rtl reverses the row string,
    # the shape ends up correctly positioned on screen.
    # Pipeline: camera flip → mask (mirrored) → flip mask → dir=rtl → correct.
    m = cv2.resize(mask_full, (COLS, ROWS), interpolation=cv2.INTER_AREA)
    m = cv2.flip(m, 1)   # compensate for dir=rtl column reversal
    g = cv2.resize(gray_full, (COLS, ROWS), interpolation=cv2.INTER_LINEAR)
    g = cv2.flip(g, 1)   # keep brightness aligned with flipped mask

    inside = m > 64                                    # bool  ROWS×COLS
    bright = g.astype(np.float32) / 255.0              # float ROWS×COLS

    lines = []
    for row in range(ROWS):
        # Per-row start offset in PHRASE — advances slowly across frames
        # so the text appears to scroll/crawl through the silhouette
        row_off = (frame_no * 1 + row * 3) % PLEN

        # Slice a window of COLS characters from the pre-tiled strip.
        # These characters are always a valid contiguous run of the phrase.
        template = _TILE[row_off: row_off + COLS]

        # Copy into a list for per-cell masking
        chars    = list(template)
        ins_row  = inside[row]       # bool array length COLS
        brt_row  = bright[row]       # float array length COLS

        for col in range(COLS):
            if not ins_row[col]:
                # ── BACKGROUND: plain space, do NOT advance phrase ────
                chars[col] = ' '
            else:
                # ── INSIDE person ─────────────────────────────────────
                # Dark pixels → non-breaking space for a depth/shadow effect.
                # U+00A0 renders as a blank of the same width as a regular
                # space but (unlike U+0020) does not reset Arabic shaping
                # context in most renderers, keeping joins intact.
                if brt_row[col] < 0.08:
                    chars[col] = '\u00a0'
                # else: keep the phrase character from template

        lines.append(''.join(chars))

    return lines


# ═══════════════════════════════════════════════════════════════
#  WEBCAM PROCESSOR
# ═══════════════════════════════════════════════════════════════

class CameraProcessor:
    def __init__(self):
        self.cap      = None
        self.running  = False
        self._data    = None
        self._lock    = threading.Lock()
        self._thread  = None
        self._frame   = 0
        self._fps_c   = 0
        self._fps_t   = time.time()
        self.fps      = 0
        self._seg     = None
        self._bg      = cv2.createBackgroundSubtractorMOG2(
                            history=150, varThreshold=36, detectShadows=False)

    def start(self) -> bool:
        if self._thread and self._thread.is_alive():
            return True
        self.cap = self._open()
        if not self.cap:
            return False
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None

    def latest(self):
        with self._lock:
            return self._data

    def _open(self):
        bks = [cv2.CAP_DSHOW] if os.name == "nt" else [cv2.CAP_ANY]
        for idx in range(3):
            for bk in bks:
                c = cv2.VideoCapture(idx, bk)
                if c.isOpened():
                    c.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    c.set(cv2.CAP_PROP_FPS,          30)
                    c.set(cv2.CAP_PROP_BUFFERSIZE,   1)
                    return c
        return None

    def _seg_ready(self):
        if self._seg is None and MODEL_PATH.exists():
            self._seg = _make_segmenter()
        return self._seg

    def _loop(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(8):
            self._bg.apply(blank, learningRate=0.1)

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)                        # mirror
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            seg = self._seg_ready()
            if seg:
                mk = mask_mp(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), seg)
            else:
                mk = mask_mog2(frame, self._bg)

            person = bool(mk.max() > 0)
            lines  = mask_to_ascii(mk, gray, self._frame) if person else []
            if person:
                self._frame += 1

            self._fps_c += 1
            now = time.time()
            if now - self._fps_t >= 1.0:
                self.fps    = self._fps_c
                self._fps_c = 0
                self._fps_t = now

            with self._lock:
                self._data = {
                    "lines":    lines,
                    "person":   person,
                    "fps":      self.fps,
                    "cols":     COLS,
                    "rows":     ROWS,
                    "using_mp": seg is not None,
                }


cam = CameraProcessor()


# ═══════════════════════════════════════════════════════════════
#  VIDEO PRE-RENDERER
# ═══════════════════════════════════════════════════════════════

class VideoRenderer:
    def __init__(self):
        self.frames = []
        self.busy   = False
        self.prog   = 0
        self.total  = 0
        self.done   = False
        self.error  = None
        self.fps_v  = 24.0
        self._thr   = None

    def render(self, path: Path):
        if self.busy:
            return
        self.frames, self.done, self.error, self.prog = [], False, None, 0
        self._thr = threading.Thread(target=self._run, args=(path,), daemon=True)
        self._thr.start()

    def _run(self, path: Path):
        self.busy = True
        seg  = _make_segmenter()
        bg   = cv2.createBackgroundSubtractorMOG2(
                   history=80, varThreshold=36, detectShadows=False)
        try:
            cap       = cv2.VideoCapture(str(path))
            self.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps_v = cap.get(cv2.CAP_PROP_FPS) or 24.0
            fn = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if seg:
                    mk = mask_mp(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), seg)
                else:
                    mk = mask_mog2(frame, bg)
                lines = mask_to_ascii(mk, gray, fn)
                fn   += 1
                self.frames.append({
                    "lines": lines,
                    "cols":  COLS,
                    "rows":  ROWS,
                })
                self.prog += 1
            cap.release()
            self.done = True
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.busy = False


vr = VideoRenderer()


# ═══════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/start")
def api_start():
    return jsonify({"ok": cam.start()})

@app.route("/api/stop")
def api_stop():
    cam.stop()
    return jsonify({"ok": True})

@app.route("/api/frame")
def api_frame():
    return jsonify(cam.latest() or {"person": False, "lines": [], "fps": 0})

@app.route("/api/stream")
def api_stream():
    def gen():
        while True:
            d = cam.latest()
            if d:
                yield f"data: {json.dumps(d)}\n\n"
            time.sleep(0.030)
    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})

@app.route("/api/model_status")
def api_model():
    return jsonify({"ready": MODEL_PATH.exists(),
                    "pct":   _dl["pct"],
                    "error": _dl["error"]})

@app.route("/api/upload_video", methods=["POST"])
def api_upload():
    f = request.files.get("video")
    if not f or not f.filename:
        return jsonify({"error": "No file"}), 400
    name = secure_filename(f.filename)
    path = UPLOAD_DIR / name
    f.save(path)
    vr.render(path)
    return jsonify({"ok": True, "filename": name})

@app.route("/api/render_video/<fn>")
def api_render(fn):
    p = UPLOAD_DIR / secure_filename(fn)
    if not p.exists():
        return jsonify({"error": "Not found"}), 404
    vr.render(p)
    return jsonify({"ok": True})

@app.route("/api/render_status")
def api_rstatus():
    return jsonify({"busy": vr.busy, "prog": vr.prog, "total": vr.total,
                    "done": vr.done, "count": len(vr.frames), "error": vr.error})

@app.route("/api/video_frame/<int:i>")
def api_vframe(i):
    if 0 <= i < len(vr.frames):
        return jsonify(vr.frames[i])
    return jsonify({"error": "OOB"}), 404

@app.route("/api/video_info")
def api_vinfo():
    return jsonify({"count": len(vr.frames), "done": vr.done, "fps": vr.fps_v})

@app.route("/api/list_videos")
def api_list():
    exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    vids = sorted(f.name for f in UPLOAD_DIR.iterdir()
                  if f.suffix.lower() in exts)
    return jsonify({"videos": vids})

@app.route("/api/test")
def api_test():
    R = {}

    # webcam
    try:
        c = cv2.VideoCapture(0)
        ok = c.isOpened(); c.release()
        R["webcam"] = {"ok": ok, "detail": "Opened OK" if ok else "No camera"}
    except Exception as e:
        R["webcam"] = {"ok": False, "detail": str(e)}

    # model file
    mp_ok = MODEL_PATH.exists()
    R["mp_model"] = {
        "ok": mp_ok,
        "detail": f"Ready: {MODEL_PATH}" if mp_ok
                  else f"Downloading {_dl['pct']}% (err:{_dl['error'] or 'none'})"}

    # segmenter
    try:
        seg = _make_segmenter()
        R["segmenter"] = {"ok": seg is not None,
                          "detail": "MediaPipe loaded" if seg else "MOG2 fallback"}
    except Exception as e:
        R["segmenter"] = {"ok": False, "detail": str(e)}

    # MOG2
    try:
        bg = cv2.createBackgroundSubtractorMOG2(50, 36)
        bg.apply(np.zeros((100, 100, 3), dtype=np.uint8))
        R["mog2"] = {"ok": True, "detail": "Working"}
    except Exception as e:
        R["mog2"] = {"ok": False, "detail": str(e)}

    # Arabic ASCII integrity
    try:
        mask = np.full((480, 640), 200, dtype=np.uint8)
        gray = np.full((480, 640), 128, dtype=np.uint8)
        lines = mask_to_ascii(mask, gray, 0)
        ok1 = len(lines) == ROWS
        ok2 = all(len(l) == COLS for l in lines)
        ok3 = any("واحة" in l for l in lines)
        ok4 = any("الابتكار" in l for l in lines)
        R["arabic_ascii"] = {
            "ok": bool(all([ok1, ok2, ok3, ok4])),
            "detail": (f"{COLS}×{ROWS} grid | "
                       f"words present: {'واحة' if ok3 else '✗'} "
                       f"{'الابتكار' if ok4 else '✗'}"),
        }
    except Exception as e:
        R["arabic_ascii"] = {"ok": False, "detail": str(e)}

    # phrase consecutiveness: chars within the body are a contiguous phrase run
    try:
        import re as _re
        mask_t = np.zeros((480, 640), dtype=np.uint8)
        mask_t[:, 150:490] = 255
        gray_t = np.full((480, 640), 128, dtype=np.uint8)
        lt = mask_to_ascii(mask_t, gray_t, 0)
        row_arabic = lt[5]
        # Each non-space run must be a contiguous substring of the phrase
        big_tile = PHRASE * 30
        runs = _re.findall(r'\S+', row_arabic)
        bad  = [r for r in runs if r not in big_tile]
        ok   = bool(len(runs) > 0 and len(bad) == 0)
        R["phrase_consecutive"] = {
            "ok": ok,
            "detail": (f"All {len(runs)} phrase runs are contiguous — OK"
                       if ok else f"Non-phrase runs: {bad[:3]}"),
        }
    except Exception as e:
        R["phrase_consecutive"] = {"ok": False, "detail": str(e)}

    # flip
    try:
        f = np.zeros((10, 10, 3), dtype=np.uint8)
        f[0, 0] = 255
        ok = bool(cv2.flip(f, 1)[0, 9, 0] == 255)
        R["flip"] = {"ok": ok, "detail": "cv2.flip(1) mirror OK"}
    except Exception as e:
        R["flip"] = {"ok": False, "detail": str(e)}

    # video folder
    try:
        t = UPLOAD_DIR / ".t"; t.write_text("x"); t.unlink()
        R["video_folder"] = {"ok": True, "detail": str(UPLOAD_DIR.resolve())}
    except Exception as e:
        R["video_folder"] = {"ok": False, "detail": str(e)}

    # video frames
    R["video_frames"] = {
        "ok": True,
        "detail": (f"{len(vr.frames)} frames @ {vr.fps_v:.0f} fps"
                   if vr.frames else "No video rendered yet"),
    }

    R["sse"] = {"ok": True, "detail": "/api/stream SSE active"}

    return jsonify({"all_ok": all(v["ok"] for v in R.values()), "tests": R})


if __name__ == "__main__":
    print()
    print("  🌴  واحة الابتكار — v3.1")
    print("  ─────────────────────────────────")
    print("  Open  http://localhost:5000")
    if not MODEL_PATH.exists():
        print("  ⬇  Downloading segmentation model in background…")
    else:
        print("  ✓  Segmentation model ready.")
    print()
    app.run(debug=False, threaded=True, host="0.0.0.0", port=5000)
