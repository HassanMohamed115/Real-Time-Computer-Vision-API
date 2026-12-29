"""Video job tests with a fake detector and small generated videos."""

import subprocess
import time

import cv2
import imageio_ffmpeg
import pytest
from prometheus_client import REGISTRY

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def make_video(path, size="160x120", seconds=1, fps=10, audio=False, extra=()) -> bytes:
    source = f"testsrc=size={size}:rate={fps}:duration={seconds}"
    command = [FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", source]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=duration={seconds}"]
    subprocess.run([*command, *extra, str(path)], check=True)
    return path.read_bytes()


@pytest.fixture
def video(tmp_path) -> bytes:
    return make_video(tmp_path / "video.mp4")


def submit(client, data: bytes, **params):
    return client.post("/detect/video", files={"file": ("video", data)}, params=params)


def wait_for(client, job_id: str, *statuses: str) -> dict:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in statuses:
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job never became {statuses}: {job}")


def process(client, tmp_path, data: bytes):
    """Run a job to the end. Returns the job, the result's frames and FFmpeg's description."""
    response = submit(client, data)
    assert response.status_code == 202, response.text
    job = wait_for(client, response.json()["job_id"], "completed", "failed")
    assert job["status"] == "completed", job["error"]

    download = client.get(job["result"]["url"])
    assert download.status_code == 200
    assert download.headers["content-type"] == "video/mp4"
    path = tmp_path / "downloaded.mp4"
    path.write_bytes(download.content)

    capture = cv2.VideoCapture(str(path))
    frames = []
    while (read := capture.read())[0]:
        frames.append(read[1])
    capture.release()
    description = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True).stderr
    return job, frames, description


def test_processes_video(client, detector, tmp_path, video):
    job, frames, description = process(client, tmp_path, video)
    assert job["progress"] == 1
    assert job["frames_done"] == job["frames_total"] == job["result"]["frames"] == 10
    assert job["result"]["max_objects_per_frame"] == {"person": 1}

    assert len(frames) == len(detector.calls) == 10
    assert frames[0].shape == (120, 160, 3)
    assert "Video: h264" in description
    assert "yuv420p" in description
    assert "10 fps" in description

    # The fake box's edge is drawn on the output but not on the source.
    source_pixel = detector.calls[0]["image"][40, 35].astype(int)
    assert abs(frames[0][40, 35].astype(int) - source_pixel).max() > 40


def test_keeps_audio(client, tmp_path):
    data = make_video(tmp_path / "sound.mp4", audio=True)
    _, _, description = process(client, tmp_path, data)
    assert "Audio: aac" in description


@pytest.mark.parametrize("extension", ["mov", "webm", "mkv", "avi"])
def test_accepts_other_containers(client, tmp_path, extension):
    _, frames, _ = process(client, tmp_path, make_video(tmp_path / f"video.{extension}"))
    assert len(frames) == 10


def test_odd_dimensions_are_padded(client, tmp_path):
    data = make_video(tmp_path / "odd.mp4", size="161x121", extra=["-pix_fmt", "yuv444p"])
    _, frames, _ = process(client, tmp_path, data)
    assert frames[0].shape == (122, 162, 3)


def test_rotated_phone_video_comes_out_upright(client, tmp_path, video):
    rotated = tmp_path / "rotated.mp4"
    source = ["-display_rotation", "90", "-i", str(tmp_path / "video.mp4")]
    subprocess.run([FFMPEG, "-loglevel", "error", *source, "-c", "copy", str(rotated)], check=True)
    _, frames, _ = process(client, tmp_path, rotated.read_bytes())
    assert frames[0].shape == (160, 120, 3)


def test_thresholds_reach_the_detector(client, detector, video):
    job_id = submit(client, video, confidence=0, iou=0.5).json()["job_id"]
    wait_for(client, job_id, "completed")
    assert (detector.calls[0]["confidence"], detector.calls[0]["iou"]) == (0, 0.5)


def test_queue_and_unfinished_jobs(client, detector, jobs, tmp_path, video):
    detector.may_run.clear()
    first = submit(client, video)
    first_id = first.json()["job_id"]
    assert first.headers["location"].endswith(f"/jobs/{first_id}")
    assert wait_for(client, first_id, "processing")["progress"] == 0
    assert client.get(f"/jobs/{first_id}/result").status_code == 409

    second_id = submit(client, video).json()["job_id"]
    assert client.get(f"/jobs/{second_id}").json()["status"] == "queued"
    assert client.get("/health").status_code == 200

    # One running and one waiting is the limit in these tests.
    assert submit(client, video).status_code == 503
    assert len(list((tmp_path / "jobs").iterdir())) == 2

    detector.may_run.set()
    wait_for(client, first_id, "completed")
    wait_for(client, second_id, "completed")


def test_failure_is_reported_without_internal_details(client, detector, tmp_path, video):
    def broken_predict(*args):
        raise RuntimeError("secret detail")

    detector.predict = broken_predict
    job = wait_for(client, submit(client, video).json()["job_id"], "completed", "failed")
    assert job["status"] == "failed"
    assert job["error"] == "The video could not be processed."
    assert client.get(f"/jobs/{job['job_id']}/result").status_code == 409
    assert list((tmp_path / "jobs").iterdir()) == []

    # The worker survives and takes the next job.
    del detector.predict
    wait_for(client, submit(client, video).json()["job_id"], "completed")


def test_unknown_job(client):
    assert client.get("/jobs/nope").status_code == 404
    assert client.get("/jobs/nope/result").status_code == 404


def test_expired_job_is_deleted(client, jobs, tmp_path, video):
    job_id = submit(client, video).json()["job_id"]
    wait_for(client, job_id, "completed")
    jobs._ttl_seconds = -1
    assert client.get(f"/jobs/{job_id}").status_code == 404
    assert list((tmp_path / "jobs").iterdir()) == []


def test_shutdown_stops_a_running_job(client, detector, jobs, tmp_path, video):
    detector.may_run.clear()
    job_id = submit(client, video).json()["job_id"]
    wait_for(client, job_id, "processing")
    jobs._stopping.set()
    detector.may_run.set()
    jobs.shutdown()
    assert jobs.get(job_id).status == "failed"
    assert len(detector.calls) < 10


@pytest.mark.parametrize(
    "data",
    [b"", b"not a video", b"#EXTM3U\n#EXTINF:1,\nhttp://127.0.0.1:1/a.ts\n", b"\0\0\0\x18ftypisom"],
    ids=["empty", "text", "playlist", "header-only"],
)
def test_rejects_unreadable_files(client, tmp_path, data):
    assert submit(client, data).status_code == 415
    assert list((tmp_path / "jobs").iterdir()) == []


def test_rejects_videos_over_the_limits(client, tmp_path):
    too_long = make_video(tmp_path / "long.mp4", seconds=4)
    too_wide = make_video(tmp_path / "wide.mp4", size="1280x960", fps=2)
    for data in (too_long, too_wide, b"0" * (1024 * 1024 + 1)):
        assert submit(client, data).status_code == 413
    assert list((tmp_path / "jobs").iterdir()) == []


def test_length_limit_applies_when_the_file_does_not_state_it(client, tmp_path):
    # Written to a pipe, as browsers record: the header has no duration.
    source = ["-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=4"]
    data = subprocess.run(
        [FFMPEG, "-loglevel", "error", *source, "-f", "webm", "pipe:1"],
        check=True,
        capture_output=True,
    ).stdout
    response = submit(client, data)
    assert response.status_code == 202
    assert response.json()["frames_total"] is None
    job = wait_for(client, response.json()["job_id"], "completed", "failed")
    assert job["error"] == "Video is longer than 3 seconds."


def test_jobs_are_measured(client, detector, video):
    def read(name, **labels):
        return REGISTRY.get_sample_value(name, labels)

    def snapshot():
        return (
            read("cv_frames_processed_total", source="video"),
            read("cv_video_jobs_total", status="completed"),
            read("cv_video_jobs_total", status="failed"),
            read("cv_videos_waiting"),
        )

    before = snapshot()
    detector.may_run.clear()
    first_id = submit(client, video).json()["job_id"]
    wait_for(client, first_id, "processing")
    second_id = submit(client, video).json()["job_id"]
    assert snapshot()[3] - before[3] == 1

    detector.may_run.set()
    wait_for(client, first_id, "completed")
    wait_for(client, second_id, "completed")
    detector.predict = None  # Calling it raises an error.
    wait_for(client, submit(client, video).json()["job_id"], "failed")

    # The counters are updated just after the status, so give them a moment.
    time.sleep(0.2)
    change = [after - start for after, start in zip(snapshot(), before, strict=True)]
    assert change == [20, 2, 1, 0]
