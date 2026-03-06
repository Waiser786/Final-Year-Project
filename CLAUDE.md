# CLAUDE.md — AI Assistant Guide for Final-Year-Project

This file provides context for AI assistants (Claude, Copilot, etc.) working on this codebase. It covers architecture, conventions, and workflows.

---

## Project Overview

This is a **gait-based intoxication detection system** built as a university final-year project. A user uploads an MP4 video of a person walking; the system:

1. Samples 10 frames from the video
2. Runs YOLOv8 pose detection to extract ankle keypoints
3. Computes gait metrics (stride length, symmetry, variability)
4. Feeds metrics into a trained LSTM classifier
5. Returns a **Normal / Drunk** prediction with a confidence percentage

The project has two components:

| Directory | Purpose |
|-----------|---------|
| `Final Project/` | Production Flask web app (inference) |
| `Training the LSTM/` | Offline model training pipeline |

---

## Repository Structure

```
Final-Year-Project/
├── Final Project/                    # Flask web application
│   ├── app.py                        # Main backend (369 lines)
│   ├── trained_lstm_model.keras      # Trained LSTM weights (~296 KB)
│   ├── yolov8s-pose.pt               # YOLOv8s-pose weights (~23.5 MB)
│   ├── scaler.save                   # Serialised MinMaxScaler (joblib)
│   ├── preprocessing_params.json     # Preprocessing hyper-parameters
│   ├── ankle_coordinates.csv         # Sample/debug output
│   ├── stride_lengths_with_symmetry_and_variability.csv  # Sample output
│   ├── static/
│   │   ├── script.js                 # Client-side JS (52 lines)
│   │   └── styles.css                # UI styles (119 lines)
│   ├── templates/
│   │   └── index.html                # Jinja2 template (45 lines)
│   └── uploads/                      # Video storage (auto-created)
│       ├── drunk[1-8].mp4            # Test: intoxicated gait
│       ├── normal[1-8].mp4           # Test: normal gait
│       └── processed_*.mp4           # Output: skeleton-overlay videos
│
├── Training the LSTM/                # Offline training pipeline
│   ├── main.py                       # Training script (256 lines)
│   ├── preprocessing_params.json
│   ├── trained_lstm_model.keras
│   ├── scaler.save
│   └── yolov8s-pose.pt
│
├── README.md                         # Minimal project readme
└── CLAUDE.md                         # This file
```

---

## Technology Stack

### Backend / ML
| Library | Purpose |
|---------|---------|
| Flask | Web framework |
| flask-cors | Cross-origin request handling |
| opencv-python (`cv2`) | Video I/O, frame extraction, skeleton drawing |
| ultralytics | YOLOv8 pose detection |
| tensorflow / keras | LSTM model loading and inference |
| scikit-learn | MinMaxScaler feature normalisation |
| joblib | Scaler serialisation/deserialisation |
| numpy | Numerical array operations |
| pandas | Tabular data (CSV) processing |
| tqdm | Progress bars (training only) |
| werkzeug | Secure filename handling |

### Frontend
- Vanilla HTML5 / CSS3 / JavaScript (no build tool, no framework)
- Fetch API for async calls to Flask
- Jinja2 templating (single page)

### Models
- **YOLOv8s-pose** (`yolov8s-pose.pt`) — detects 17 COCO keypoints
- **Custom LSTM** (`trained_lstm_model.keras`) — binary gait classifier

---

## Running the Application

```bash
# From the "Final Project" directory
cd "Final Project"
python app.py
# Server starts at http://0.0.0.0:5000 (debug=True)
```

There is no `requirements.txt`. Install dependencies manually:

```bash
pip install flask flask-cors opencv-python numpy pandas tqdm ultralytics joblib tensorflow scikit-learn werkzeug
```

---

## API Reference

### `GET /`
Serves `templates/index.html`.

### `POST /process`
Accepts a multipart form upload (`file` field) containing an MP4 video.

**Pipeline:**
1. Saves video to `uploads/<secure_filename>`
2. Opens video with `cv2.VideoCapture`
3. Selects 10 evenly-spaced frame indices
4. For each frame: runs YOLOv8 pose detection, draws skeleton, records ankle coords
5. Writes processed video (`processed_<filename>`) at 1 FPS
6. Calculates stride metrics from ankle coords
7. Normalises with `scaler.save`, pads sequence to length 10, masks with `-1.0`
8. Runs LSTM inference
9. Returns JSON:

```json
{
  "prediction": "Normal" | "Drunk",
  "probability": 82.5,
  "processed_video": "processed_filename.mp4"
}
```

On error returns:
```json
{ "error": "<message>" }
```

### `GET /uploads/<filename>`
Serves files from the `uploads/` folder (both originals and processed videos).

---

## ML Pipeline Details

### Keypoint Mapping (COCO 17 keypoints)
| Index | Keypoint |
|-------|----------|
| 0 | nose |
| 1–4 | eyes, ears |
| 5–10 | shoulders, elbows, wrists |
| 11–12 | hips |
| 13–14 | knees |
| **15** | **left ankle** |
| **16** | **right ankle** |

Only indices 15 and 16 are used for gait feature extraction.

### Feature Engineering
| Feature | Calculation |
|---------|-------------|
| `left_stride_length` | Euclidean distance between consecutive left-ankle positions |
| `right_stride_length` | Euclidean distance between consecutive right-ankle positions |
| `gait_symmetry` | `abs(left - right) / max(left, right)` (0 = perfect symmetry) |
| `left_stride_variability` | `std(left_strides) / mean(left_strides)` (coefficient of variation) |
| `right_stride_variability` | Same for right side |

### Preprocessing Config (`preprocessing_params.json`)
```json
{
  "max_sequence_length": 10,
  "mask_value": -1.0,
  "feature_columns": [
    "left_stride_length",
    "right_stride_length",
    "gait_symmetry",
    "left_stride_variability",
    "right_stride_variability"
  ]
}
```

### LSTM Architecture
```
Input shape: (10, 5)  → 10 time steps, 5 features
Masking layer (mask_value=-1.0)
LSTM(64 units)
Dropout(0.5)
Dense(64, relu)
Dropout(0.5)
Dense(1, sigmoid)

Optimizer: Adam
Loss: binary_crossentropy
Epochs: 20  |  Batch size: 16
```

---

## Training Workflow

Edit `Training the LSTM/main.py`, then run:

```bash
cd "Training the LSTM"
python main.py
```

The script expects labeled MP4 files in the working directory:
- `drunk[N].mp4` — intoxicated gait samples (up to 200)
- `normal[N].mp4` — normal gait samples (up to 200)

Outputs: `trained_lstm_model.keras`, `scaler.save`, `preprocessing_params.json`

Copy these three files into `Final Project/` to update the production model.

---

## Code Conventions

### Python
- **Style:** snake_case for variables and functions; no linter/formatter configured
- **Helper functions** are defined at module level in `app.py`:
  - `calculate_stride_length(coords)`
  - `calculate_gait_symmetry(left, right)`
  - `calculate_stride_variability(strides)`
- **Error handling:** bare `try/except Exception as e` blocks in Flask routes; errors returned as JSON
- **NaN handling:** `dropna()` / `fillna(0)` on DataFrames before feeding the model
- **File paths:** `os.path.join` throughout; `app.config['UPLOAD_FOLDER']` for the uploads directory

### JavaScript
- **No framework** — plain ES6 with `addEventListener` and `fetch`
- Appends `?t=<timestamp>` to video `src` URLs to bust the browser cache after processing
- Displays results by directly mutating `innerHTML` / `textContent`

### HTML/CSS
- Single-page app; all logic in `index.html` + `static/script.js`
- CSS class names are lowercase hyphenated (e.g., `.result-box`, `.upload-btn`)

---

## Known Limitations / Important Notes

1. **No `requirements.txt`** — dependencies must be installed manually.
2. **Debug mode is on** (`debug=True` in `app.py`). Disable before any production deployment.
3. **Frame sampling is fixed at 10 frames** regardless of video length; very short or very long videos may produce unreliable gait metrics.
4. **YOLOv8 confidence threshold is 0.5** — low-quality videos may produce no detections, causing the route to return an error.
5. **Uploads are never deleted** — the `uploads/` folder grows indefinitely during development.
6. **Model files are binary blobs** (`*.keras`, `*.pt`, `*.save`) tracked in git — avoid making unnecessary changes to these files.
7. **CORS is enabled globally** — restrict origins in any production deployment.
8. **Processed video codec is H264** — playback requires a browser/OS that supports H264 in MP4.

---

## Git Workflow

- **Remote:** `https://github.com/Waiser786/Final-Year-Project`
- **Main branch:** `main` (or `master`)
- **Signed commits:** SSH key signing is enabled; ensure your signing key is configured before committing
- Commit message style: short imperative present tense (e.g., `Add stride variability feature`, `Fix NaN handling in preprocessing`)

```bash
git add <files>
git commit -m "Your message"
git push -u origin <branch>
```

---

## File Modification Guide

| Task | Files to change |
|------|----------------|
| Change Flask routes / processing logic | `Final Project/app.py` |
| Update UI layout | `Final Project/templates/index.html` |
| Update frontend behaviour | `Final Project/static/script.js` |
| Update styles | `Final Project/static/styles.css` |
| Retrain / modify LSTM | `Training the LSTM/main.py` |
| Change preprocessing params | `preprocessing_params.json` (both copies) + `main.py` |
| Replace model | `trained_lstm_model.keras` + `scaler.save` (both directories) |
