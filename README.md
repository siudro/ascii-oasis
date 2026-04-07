# واحة الابتكار — ASCII Art Camera

Real-time full-body ASCII art camera. Anyone detected by the webcam
is rendered entirely in glowing cursive Arabic text — **"واحة الابتكار"** — 
cycling through orange, green, and dark-blue on a pure black background.

When no person is in frame, a pre-rendered video plays as ambient ASCII art.

---

## 🚀 Quick Start

### Windows (double-click)
```
run_windows.bat
```

### macOS / Linux
```bash
chmod +x run.sh && ./run.sh
```

### Manual
```bash
pip install -r requirements.txt
python app.py
# → open http://localhost:5000
```

**Requirements:** Python 3.10+ · Webcam · ~150 MB disk (OpenCV)

No internet connection needed after install. No external AI model download.

---

## 🎮 Controls

| Key | Action |
|-----|--------|
| `S` | Start / Stop camera |
| `F` | Toggle fullscreen |
| `V` | Open Video panel |
| `D` | Open Diagnostics |
| `1` | Color: Orange |
| `2` | Color: Green |
| `3` | Color: Blue |
| `4` | Color: Cycle (animated) |
| `5` | Color: Gradient per row |
| `Esc` | Close panels |

---

## 📹 Video ASCII Mode

Drop any video into the `videos/` folder or upload via the UI.
The server pre-renders it frame-by-frame. When no person is detected,
the rendered video loops automatically as ASCII art.

**Supported:** MP4 · AVI · MOV · MKV · WebM

---

## ⚙ Diagnostics Panel (`D` key)

Runs 8 server-side + 5 client-side checks:

| Test | What it verifies |
|------|-----------------|
| `webcam_access` | Camera opens at index 0/1/2 |
| `hog_detector` | OpenCV HOG people detector loaded |
| `mog2_bg_sub` | Background subtractor working |
| `ascii_generation` | Grid renders correctly |
| `video_folder` | `/videos/` is writable |
| `video_frames` | Frames in memory (after render) |
| `sse_stream` | SSE endpoint registered |
| `arabic_text` | "واحة الابتكار" present in char strip |
| Browser SSE | EventSource API available |
| Browser Webcam API | getUserMedia available |
| Arabic render | Title text visible in DOM |
| SSE active | Stream connected |
| Video frames | Frames loaded client-side |

---

## 🏗 Architecture

```
oasis_ascii/
├── app.py              ← Flask backend
│   ├── FrameProcessor  ← webcam thread + HOG+MOG2 detection
│   ├── VideoRenderer   ← background video pre-render thread
│   ├── /api/stream     ← SSE endpoint (30 fps push)
│   └── /api/test       ← full diagnostics suite
├── templates/
│   └── index.html      ← entire frontend (HTML + CSS + JS, ~500 lines)
├── videos/             ← drop videos here
├── requirements.txt
├── run_windows.bat
└── run.sh
```

**Detection pipeline (no internet needed):**
```
Webcam frame
    │
    ├─► HOG SVM person detector  →  bounding boxes
    │
    ├─► MOG2 background subtractor  →  foreground mask
    │
    └─► Combine: fg mask ∩ HOG boxes  →  clean silhouette
            │
            └─► Resize to 110×50 grid
                    │
                    └─► Map brightness → char position in "واحة الابتكار" strip
                            │
                            └─► SSE push → browser renders colored <span> rows
```

---

## ⚡ Performance Tips

- Use **Chrome** or **Edge** for best SSE performance
- Good, even lighting improves HOG detection significantly
- Stand **2–3 metres** from the camera for best full-body detection
- For slower machines, lower `ASCII_COLS = 80` / `ASCII_ROWS = 40` in `app.py`
- HOG works best for standing/walking people in full frame

---

## 🔧 Customization (`app.py`)

```python
ARABIC_TEXT  = "واحة الابتكار "   # change the text
ASCII_COLS   = 110                  # horizontal resolution
ASCII_ROWS   = 50                   # vertical resolution
HOG_THRESHOLD = 0.3                 # lower = detect more (may add false positives)
MOG2_HISTORY  = 120                 # frames BG model remembers
```
