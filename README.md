# Face Recognition Attendance System

A production-grade, real-time attendance tracking system using computer vision. Detects and identifies faces from a live webcam feed, automatically logs attendance to a CSV file, and generates daily reports with visual analytics.

---

## How the Algorithm Works

### 1. Face Encoding (Offline Phase)
`encode_faces.py` processes the `dataset/` directory. For each image it:
1. Detects face bounding boxes using **HOG + Linear SVM** (default) or **CNN** (optional, GPU-accelerated via dlib).
2. Passes each detected face through a pre-trained **ResNet-34 model** (128-dimensional embedding) provided by `face_recognition`.
3. Serializes all `(embedding, name)` pairs to `encodings.pkl`.

This is a one-time offline step. Re-run whenever the dataset changes.

### 2. Real-Time Recognition (Online Phase)
Each webcam frame is:
1. **Downscaled** to 25% resolution for detection speed (configurable).
2. Faces are located using the same HOG/CNN detector.
3. Each face embedding is compared against all known embeddings using **Euclidean distance** (`face_distance`). A match is accepted if `distance ≤ tolerance` (default `0.50`).
4. Every N-th frame is processed (default: every 2nd) to reduce CPU load without losing accuracy.

### 3. Attendance Logging
- One record per person per day (enforced both in-memory and via CSV scan on startup).
- Records: `name`, `date` (ISO), `time` (HH:MM:SS), `status`.

---

## Project Structure

```
face-recognition-attendance/
├── main.py              # CLI entry point (run / report / charts / encode / add)
├── encode_faces.py      # Offline face encoding from dataset/
├── recognizer.py        # Real-time webcam recognition engine
├── attendance_logger.py # CSV read/write + aggregation
├── reporter.py          # Daily reports + matplotlib charts
├── requirements.txt
├── attendance.csv       # Auto-created on first run
├── encodings.pkl        # Auto-created after encoding
├── dataset/             # Place person subdirectories here
│   └── John_Doe/
│       ├── img1.jpg
│       └── img2.jpg
└── reports/             # Auto-created; holds CSVs and PNG charts
```

---

## Installation

### Prerequisites
- Python 3.10+
- cmake (required to build dlib)
- A C++ compiler (gcc / clang / MSVC)

### macOS
```bash
brew install cmake
```

### Ubuntu / Debian
```bash
sudo apt-get install cmake build-essential
```

### Windows
Install [CMake](https://cmake.org/download/) and Visual Studio Build Tools.

### Python dependencies
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> `dlib` (pulled transitively by `face_recognition`) compiles from source and may take 5–10 minutes.

---

## Usage

### Step 1 — Prepare Dataset
Create a subdirectory under `dataset/` for each person. Use 3–10 clear, well-lit frontal images.

```
dataset/
    John_Doe/
        front.jpg
        smile.jpg
    Jane_Smith/
        photo.jpg
```

### Step 2 — Encode Faces
```bash
python main.py encode
```
Optional flags:
- `--model cnn` — higher accuracy (requires CUDA GPU)
- `--dataset /path/to/custom/dir`

### Step 3 — Run Attendance
```bash
python main.py run
```
- Green box + name = recognized and marked present.
- Grey box = recognized but already marked, or Unknown.
- Press `q` to quit.

### Step 4 — Add a New Person via Webcam
```bash
python main.py add "Jane Smith"
```
Captures 5 frames via webcam, saves to `dataset/Jane_Smith/`, and re-encodes automatically.

### Step 5 — Daily Report
```bash
python main.py report
python main.py report --date 2024-11-15
```

### Step 6 — Visualizations
```bash
python main.py charts
python main.py charts --days 14
```
Outputs to `reports/`:
- `attendance_trend.png` — bar+line chart of daily attendance counts
- `attendance_per_person.png` — horizontal bar chart per person

---

## Configuration

| Parameter | Default | Description |
|---|---|---|
| `--tolerance` | `0.50` | Recognition threshold. Lower = stricter. |
| `--model` | `hog` | `hog` (CPU) or `cnn` (GPU) |
| `--camera` | `0` | Camera device index |
| `--days` | `30` | History window for charts/stats |

---

## Performance Notes

- **HOG model**: ~15–25 FPS on a modern CPU (no GPU required).
- **CNN model**: ~30+ FPS with CUDA; much slower on CPU-only.
- `SCALE_FACTOR = 0.25` in `recognizer.py` controls the detection resolution tradeoff.
- `PROCESS_EVERY_N = 2` skips alternate frames; increase to reduce load on slower machines.

---

## Accuracy

The `face_recognition` library uses a dlib ResNet model achieving **99.38% accuracy** on the Labeled Faces in the Wild benchmark. In practice:
- ≥5 diverse training images per person significantly improves robustness.
- Ensure consistent lighting between training images and deployment environment.
- Tolerance `0.45–0.55` is the recommended operational range.
