# Real-Time Computer Vision API

Object detection over HTTP with YOLO11 and FastAPI.

## Status

- [x] Image detection endpoint
- [x] Video processing with background jobs
- [ ] Live streaming over WebSocket
- [ ] Prometheus and Grafana monitoring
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

Open http://127.0.0.1:8000/docs to try the API in the browser. The first start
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

### `GET /health`

Returns the loaded model and the device it runs on.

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
