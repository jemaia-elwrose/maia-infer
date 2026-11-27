# Changelog

## 0.5.0
- RF-DETR (Apache-2.0) is the default detector: the quick start, Docker Compose's default
  worker, the GPU image's default command and `examples/video_client.py` all use `rfdetr`.
  Ultralytics YOLO (AGPL-3.0) stays available as `[yolo]` / `docker compose --profile yolo`.
- The version is written once, in `maia_infer/__init__.py`; `pyproject.toml` reads it.

## 0.4.2
- `maia-infer stats` shows, per service, the frames its workers read by reference, found
  stale, or could not open (workers send these counts with their heartbeats; older brokers
  ignore them). `client.frames_sent` counts how the client's frames travelled.

## 0.4.1
- Requires maia-ring 0.1.3, which lets a ring writer running as another user (maia-gateway
  in Docker) share its rings with a group, so workers on the host can read them.

## 0.4.0
- Frames by reference: requests may carry maia-ring `FrameRef`s instead of pixels. Workers
  read the frames in place as read-only views, re-check them after inference and answer
  `stale_frame` if the ring overwrote them meanwhile (`StaleFrameError` in the client).
  1080p round trip through the broker: 4.6 ms with pixels, 0.28 ms by reference.
- The client falls back to sending pixels when a worker cannot open the ring (another
  machine, or a container without shared IPC) and remembers that per service.
- `Response.error_code`; `maia-ring` is a dependency; Docker images install git;
  `MAIA_IPC=host` in docker compose shares host memory with workers.

## 0.3.0
- Plugin workers: packages register workers under the `maia_infer.workers` entry-point
  group, so `pip install maia-face` makes `maia-infer worker face` available.
- README: licensing notes for the models you plug in (Ultralytics is AGPL-3.0).

## 0.2.1
- Broker logs show full worker ids (they were cut to 8 hex characters, so different
  workers looked identical).

## 0.2.0
- Built-in workers by name: `maia-infer worker yolo | rfdetr | echo`; custom workers from
  `file.py:Class` or `module:Class`.
- Shared `DetectionWorker` base: one output contract for every detector, class filters by
  name, BGR/RGB handling, automatic device choice (CUDA, Apple Silicon MPS, CPU).
- RF-DETR worker with optimized inference (`optimize=eager|compile|none`).
- `detections()` helper for readable results.
- Graceful shutdown on Ctrl+C and SIGTERM, `--give-up-after`, quieter reconnect logs.
- Fixed: idle workers re-registering every ~11 s (heartbeat starvation).
- GPU image on `python:3.12-slim` with pinned PyTorch wheels; headless OpenCV; build-time
  import check; persistent weight volumes.

## 0.1.0
- First release: broker with service routing, credit-based dispatch and heartbeats,
  micro-batching workers, retrying client, wire protocol without pickle, benchmark.
