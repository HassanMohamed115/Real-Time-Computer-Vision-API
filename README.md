# Real-Time Computer Vision API

Object detection over HTTP with YOLO11 and FastAPI.

## Status

- [x] Image detection endpoint
- [x] Video processing with background jobs
- [x] Live streaming over WebSocket, with a webcam demo page
- [x] Prometheus and Grafana monitoring
- [ ] Docker deployment
- [ ] ONNX Runtime benchmarks

## Setup

Needs Python 3.12. The commands are for Windows PowerShell.

```powershell
py -V:3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements-dev.txt
```

The second command installs PyTorch with NVIDIA GPU support. Without an NVIDIA
GPU, skip it; the third command then installs the default build.

## Run

```powershell
.venv\Scripts\python -m uvicorn app.main:app
```

Open http://127.0.0.1:8000 for the live webcam demo, or
http://127.0.0.1:8000/docs to try the API in the browser. The first start
downloads the YOLO11n weights (about 5 MB) into `models/`.

## Endpoints

### `POST /detect/image`

Upload a JPEG, PNG, WebP or BMP as the form field `file`.

| Query parameter | Default | Meaning |
|---|---|---|
| `confidence` | 0.25 | Drop detections scored below this |
| `iou` | 0.7 | Overlap above which duplicate boxes are merged |
| `output` | `json` | `json` for data, `image` for a JPEG with boxes drawn |

```powershell
curl.exe -F "file=@photo.jpg" "http://127.0.0.1:8000/detect/image?confidence=0.5"
curl.exe -F "file=@photo.jpg" "http://127.0.0.1:8000/detect/image?output=image" -o annotated.jpg
```

Files that are too large return 413, and files that aren't a supported image return 415.

### `POST /detect/video`

Upload an MP4, MOV, WebM, MKV or AVI as the form field `file`. It takes the
same `confidence` and `iou` parameters, and returns a `job_id` straight away
while the video is processed in the background.

```powershell
curl.exe -F "file=@clip.mp4" "http://127.0.0.1:8000/detect/video"
curl.exe "http://127.0.0.1:8000/jobs/JOB_ID"
curl.exe "http://127.0.0.1:8000/jobs/JOB_ID/result" -o annotated.mp4
```

- `GET /jobs/{job_id}` returns the status (`queued`, `processing`, `completed`
  or `failed`), the progress from 0 to 1, and a summary once it completes.
- `GET /jobs/{job_id}/result` downloads the annotated video as H.264 MP4, with
  the original sound. It returns 409 until the job completes.

Videos are processed one at a time and up to five more can wait; after that,
uploads return 503. The default limits are 200 MB and 10 minutes per video.

Jobs are kept in memory and finished videos in a temporary folder. Both are
removed after an hour, or when the server stops.

### `WS /ws/stream`

Live detection. Send each frame as one binary message holding a JPEG, PNG,
WebP or BMP. The query parameters `confidence` and `iou` work as above. The
server answers in JSON:

```json
{
  "type": "detections", "frame": 42, "dropped": 7,
  "image_width": 640, "image_height": 480,
  "detections": [{"class_id": 0, "label": "person", "confidence": 0.91,
                  "box": {"x1": 12.0, "y1": 30.5, "x2": 310.2, "y2": 478.0}}],
  "timings": {"wait_ms": 0.0, "preprocess_ms": 1.6, "inference_ms": 40.2, "postprocess_ms": 1.0}
}
```

When frames arrive faster than the model can handle them, the server keeps only
the newest and skips the rest, so the delay doesn't build up. `frame` says which
frame the answer is for, and `dropped` counts the skipped ones. A frame that
can't be read gets `{"type": "error", ...}` and the stream continues.

Four streams can be open at once; more are closed with code 1013.

Browsers only allow the camera on localhost or over HTTPS, so the demo page
needs HTTPS when you open it from another device.

### `GET /health`

Returns the loaded model and the device it runs on.

### `GET /metrics`

Metrics for Prometheus. See Monitoring below.

## Monitoring

Start the API on port 8000, then start Prometheus and Grafana with Docker:

```powershell
docker compose up -d
```

- Grafana dashboard: http://127.0.0.1:3000 (no login needed to look)
- Prometheus: http://127.0.0.1:9090

The dashboard shows image request time (p50, p95, p99), frames per second by
source, time per detection stage, skipped live frames, request outcomes and the
most detected objects. It refreshes every 5 seconds. `docker compose down` stops
both and keeps the recorded metrics.

| Metric | Labels | Meaning |
|---|---|---|
| `cv_http_requests_total` | method, path, status | HTTP requests answered |
| `cv_http_request_duration_seconds` | method, path | Request time |
| `cv_frames_processed_total` | source | Frames run through the model |
| `cv_detection_stage_seconds` | stage | Time in wait, preprocess, inference and postprocess |
| `cv_objects_detected_total` | label | Objects found, counted in every frame |
| `cv_active_streams` | | Live streams open now |
| `cv_stream_frames_dropped_total` | | Live frames skipped |
| `cv_videos_waiting` | | Videos in the queue |
| `cv_video_jobs_total` | status | Video jobs completed and failed |
| `cv_model_info` | model, device | Always 1; names the model and device |

To change things in Grafana, sign in as `admin` with the password `admin`, or
set `GRAFANA_ADMIN_PASSWORD` in `.env`. Both ports are
only open to this computer. `/metrics` has no login, so don't expose it to the
internet.

## Settings

Set these as environment variables or in a `.env` file. See `.env.example` for
the full list. `CV_DEVICE` accepts `auto`, `cpu` or `cuda:0`.

## Tests

```powershell
.venv\Scripts\python -m pytest                  # everything
.venv\Scripts\python -m pytest -m "not model"   # fast tests, no model needed
.venv\Scripts\python -m ruff check .
```

## Licence note

Ultralytics YOLO is licensed under AGPL-3.0. Closed-source commercial use needs
a licence from Ultralytics.
