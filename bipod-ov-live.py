#!/usr/bin/env python3
"""
Bipod Live v1 — event-triggered camera recorder with YOLO + ByteTrack.

Install (Linux/Windows Python):
    python -m pip install ultralytics "ultralytics[export-openvino]" openvino \
        supervision trackers PyYAML

Example config:
    cameras:
      - name: driveway
        url: "rtsp://user:password@192.168.1.20:554/stream"
      - name: shed
        url: "http://192.168.1.21/video.mjpg"

    detection:
      model: "./yolo26n_openvino_model"
      interval: 2.0
      confidence: 0.40
      classes: ["person", "car", "bus", "truck", "motorcycle", "bicycle", "dog", "cat"]
      device: "cpu"

    tracking:
      track_buffer: 30
      event_timeout: 10.0
      recording_grace: 5.0
      max_stationary_seconds: 30.0
      min_move_ratio: 0.02

    recording:
      output: "./recordings"
      prebuffer_seconds: 8.0
      max_event_seconds: 3600
      fourcc: "mp4v"

Run:
    python bipod-live.py -c config.yaml

Notes:
- This v1 decodes each stream with OpenCV and records decoded frames (re-encoded),
  rather than copying compressed RTSP packets. This is simpler and more portable,
  but consumes CPU and may produce variable-rate video if a stream stalls.
- A per-camera capture loop keeps the recent frame buffer and writes video while
  an event is active. Detection runs in that same loop at the configured cadence;
  inference latency can cause frames to be missed. This is a prototype baseline.
- Track IDs are temporary tracking identifiers, not identities.
- Configure only cameras you own or are authorized to monitor.
"""

import argparse
import csv
import math
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import yaml
from trackers import ByteTrackTracker
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(prog="bipod-live")
    p.add_argument("-c", "--config", default="bipod-ov-live-config.yaml", help="YAML configuration file")
    p.add_argument("--model", help="Override model path from config")
    p.add_argument("--output", help="Override recording output directory")
    p.add_argument("--interval", type=float, help="Override detection interval (seconds)")
    p.add_argument("--conf", type=float, help="Override detection confidence")
    p.add_argument("--list-classes", action="store_true", help="Print model classes and exit")
    return p.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict) or not isinstance(cfg.get("cameras"), list) or not cfg["cameras"]:
        raise ValueError("Config must contain a non-empty 'cameras' list.")
    for i, cam in enumerate(cfg["cameras"]):
        if not isinstance(cam, dict) or not cam.get("name") or not cam.get("url"):
            raise ValueError(f"Camera entry {i} must have a 'name' and 'url'.")
    return cfg


def safe_name(s):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s).strip("_") or "camera"


def append_csv(path, row, header):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(header)
        writer.writerow(row)


class CameraWorker(threading.Thread):
    def __init__(self, camera, cfg, model, stop_event, log_path):
        super().__init__(daemon=True, name=f"Bipod-{camera['name']}")
        self.camera = camera
        self.cfg = cfg
        self.model = model
        self.model_lock = cfg.get("_model_lock")
        self.stop_event = stop_event
        self.log_path = log_path
        self.name_safe = safe_name(camera["name"])
        self.url = camera["url"]

        detection = cfg.get("detection", {})
        tracking = cfg.get("tracking", {})
        recording = cfg.get("recording", {})

        self.interval = float(detection.get("interval", 2.0))
        self.conf = float(detection.get("confidence", 0.40))
        self.classes_filter = detection.get("classes", None)
        self.track_buffer = int(tracking.get("track_buffer", 30))
        self.event_timeout = float(tracking.get("event_timeout", 10.0))
        self.recording_grace = float(tracking.get("recording_grace", tracking.get("event_timeout", 10.0)))
        self.max_stationary_seconds = float(tracking.get("max_stationary_seconds", 30.0))
        self.min_move_ratio = float(tracking.get("min_move_ratio", 0.02))
        self.prebuffer_seconds = float(recording.get("prebuffer_seconds", 8.0))
        self.max_event_seconds = float(recording.get("max_event_seconds", 3600))
        self.fourcc_name = str(recording.get("fourcc", "mp4v"))[:4]
        self.output_root = Path(recording.get("output", "./recordings")) / self.name_safe

        self.frame_buffer = deque()
        self.buffer_seconds = max(0.0, self.prebuffer_seconds)
        self.event_start = None
        self.last_activity = 0.0
        self.event_writer = None
        self.event_path = None
        self.event_frame_size = None
        self.event_fps = 20.0
        self.event_frames_written = 0
        self.event_labels = set()
        self.event_track_ids = set()
        self.event_start_wall = None
        self.tracker = ByteTrackTracker()
        # Maps track_id -> {"center": (cx, cy), "last_seen": now, "stationary_since": now_or_None}
        self.track_motion = {}

    def log(self, level, msg):
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.camera['name']}] [{level}] {msg}", flush=True)

    def open_capture(self):
        cap = cv2.VideoCapture(self.url)
        # Try to reduce RTSP latency; backend may ignore these properties.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        return cap

    def _filter_stationary_tracks(self, tracked, frame_shape, now):
        """Return indices of tracked detections that are still active (not parked past dwell limit)."""
        h, w = frame_shape[:2]
        diag = math.hypot(w, h)
        min_move_px = max(1.0, diag * max(0.0, self.min_move_ratio))
        stale_cutoff = max(self.interval * 3.0, self.recording_grace)

        # Prune old track motion state for tracks not seen recently.
        expired_tids = [
            tid for tid, info in self.track_motion.items()
            if (now - info["last_seen"]) > stale_cutoff
        ]
        for tid in expired_tids:
            del self.track_motion[tid]

        tids_iter = (
            tracked.tracker_id
            if tracked.tracker_id is not None
            else [None] * len(tracked)
        )
        xyxy_arr = tracked.xyxy

        keep_indices = []
        for idx, (box, tid) in enumerate(zip(xyxy_arr, tids_iter)):
            cx = 0.5 * (float(box[0]) + float(box[2]))
            cy = 0.5 * (float(box[1]) + float(box[3]))

            if tid is None or self.max_stationary_seconds <= 0:
                keep_indices.append(idx)
                continue

            tid_int = int(tid)
            state = self.track_motion.get(tid_int)
            if state is None:
                self.track_motion[tid_int] = {
                    "center": (cx, cy),
                    "last_seen": now,
                    "stationary_since": now,
                }
                keep_indices.append(idx)
                continue

            prev_cx, prev_cy = state["center"]
            moved_px = math.hypot(cx - prev_cx, cy - prev_cy)
            state["last_seen"] = now

            if moved_px >= min_move_px:
                # Object moved noticeably: reset anchor center and dwell timer.
                state["center"] = (cx, cy)
                state["stationary_since"] = now
                keep_indices.append(idx)
            else:
                stationary_since = state["stationary_since"]
                if stationary_since is None:
                    state["stationary_since"] = now
                    keep_indices.append(idx)
                elif (now - stationary_since) < self.max_stationary_seconds:
                    keep_indices.append(idx)
                # Else: stationary longer than max_stationary_seconds -> exclude from active trigger.

        return keep_indices

    def run(self):
        self.output_root.mkdir(parents=True, exist_ok=True)
        cap = None
        reconnect_delay = 1.0
        next_detection = 0.0
        last_frame_time = None
        frame_count = 0
        self.log("INFO", "worker started")

        try:
            while not self.stop_event.is_set():
                if cap is None or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    self.log("INFO", "connecting to stream")
                    cap = self.open_capture()
                    if not cap.isOpened():
                        self.log("WARN", f"connection failed; retrying in {reconnect_delay:.1f}s")
                        self.stop_event.wait(reconnect_delay)
                        reconnect_delay = min(reconnect_delay * 2.0, 30.0)
                        cap = None
                        continue
                    reconnect_delay = 1.0
                    self.log("INFO", "connected")

                ok, frame = cap.read()
                if not ok or frame is None:
                    self.log("WARN", "frame read failed; reconnecting")
                    cap.release()
                    cap = None
                    self.finalize_event("stream_disconnect")
                    self.stop_event.wait(1.0)
                    continue

                now = time.monotonic()
                h, w = frame.shape[:2]
                if last_frame_time is not None:
                    dt = now - last_frame_time
                    if 0.001 < dt < 2.0:
                        self.event_fps = 0.9 * self.event_fps + 0.1 * (1.0 / dt)
                last_frame_time = now
                frame_count += 1

                # Keep a bounded pre-event frame ring buffer.
                self.frame_buffer.append((now, frame.copy()))
                cutoff = now - self.buffer_seconds
                while self.frame_buffer and self.frame_buffer[0][0] < cutoff:
                    self.frame_buffer.popleft()

                if now >= next_detection:
                    next_detection = now + max(0.1, self.interval)
                    self.detect_and_update(frame, now, fallback_size=(w, h))

                # Record frame while event is active; event activity is updated by inference.
                if self.event_writer is not None:
                    if now - self.event_start > self.max_event_seconds:
                        self.finalize_event("max_event_length")
                    elif now > self.last_activity + self.recording_grace:
                        self.finalize_event("timeout")
                    else:
                        self.write_frame(frame)

                if frame_count % 1000 == 0:
                    self.log("INFO", f"frames read: {frame_count}")

        except Exception as exc:
            self.log("ERROR", f"worker crashed: {exc}")
        finally:
            if cap is not None:
                cap.release()
            self.finalize_event("shutdown")
            self.log("INFO", "worker stopped")

    def detect_and_update(self, frame, now, fallback_size=None):
        try:
            with self.model_lock:
                results = self.model.predict(frame, conf=self.conf, verbose=False)[0]
            if results.boxes is None or len(results.boxes) == 0:
                detections = sv.Detections.empty()
            else:
                detections = sv.Detections(
                    xyxy=results.boxes.xyxy.cpu().numpy(),
                    confidence=results.boxes.conf.cpu().numpy(),
                    class_id=results.boxes.cls.cpu().numpy().astype(int),
                )

            if self.classes_filter and len(detections) > 0:
                allowed = set(self.classes_filter)
                names = self.model.names
                keep = np.array([names[int(cid)] in allowed for cid in detections.class_id], dtype=bool)
                detections = detections[keep]

            tracked = self.tracker.update(detections)
            if tracked.tracker_id is not None and len(tracked) > 0:
                tracked = tracked[tracked.tracker_id != -1]

            if len(tracked) > 0:
                keep_idx = self._filter_stationary_tracks(tracked, frame.shape, now)
                if len(keep_idx) < len(tracked):
                    mask = np.zeros(len(tracked), dtype=bool)
                    mask[keep_idx] = True
                    tracked = tracked[mask]

            active = len(tracked) > 0

            if active:
                self.last_activity = now
                if self.event_writer is None:
                    self.start_event(now, fallback_size=fallback_size)
                tids_iter = (
                    tracked.tracker_id
                    if tracked.tracker_id is not None
                    else [None] * len(tracked)
                )
                for cid, tid in zip(tracked.class_id, tids_iter):
                    label = str(self.model.names[int(cid)])
                    if tid is not None:
                        self.event_track_ids.add(int(tid))
                    self.event_labels.add(label)
                self.log("EVENT", f"tracked detections: {self.describe(tracked)}")
            elif self.event_writer is not None:
                self.log("INFO", "no active moving detections in sampled frame; waiting for timeout")
        except Exception as exc:
            self.log("WARN", f"inference/tracking error: {exc}")

    def describe(self, tracked):
        bits = []
        if tracked.class_id is None:
            return "objects"
        tids_iter = (
            tracked.tracker_id
            if tracked.tracker_id is not None
            else [None] * len(tracked)
        )
        for cid, tid in zip(tracked.class_id, tids_iter):
            name = self.model.names[int(cid)]
            bits.append(f"{name}#{tid if tid is not None else '?'}")
        return ", ".join(bits) or "objects"

    def start_event(self, now, fallback_size=None):
        if self.event_writer is not None:
            return
        self.event_start = now
        self.last_activity = now
        self.event_start_wall = datetime.now()
        self.event_frames_written = 0
        self.event_labels = set()
        self.event_track_ids = set()

        day = self.event_start_wall.strftime("%Y-%m-%d")
        stamp = self.event_start_wall.strftime("%Y%m%d_%H%M%S")
        folder = self.output_root / day
        folder.mkdir(parents=True, exist_ok=True)
        self.event_path = folder / f"event_{stamp}.mp4"

        if self.frame_buffer:
            sample = self.frame_buffer[-1][1]
            self.event_frame_size = (sample.shape[1], sample.shape[0])
        else:
            self.event_frame_size = fallback_size

        if not self.event_frame_size or self.event_frame_size[0] <= 0 or self.event_frame_size[1] <= 0:
            self.log("ERROR", "invalid frame size; cannot start recording")
            self.event_writer = None
            return

        fourcc = cv2.VideoWriter_fourcc(*self.fourcc_name)
        self.event_writer = cv2.VideoWriter(
            str(self.event_path), fourcc, max(1.0, self.event_fps), self.event_frame_size
        )
        if not self.event_writer.isOpened():
            self.log("ERROR", f"video writer failed to open: {self.event_path}")
            self.event_writer.release()
            self.event_writer = None
            return

        # Write prebuffered frames (frames retained prior to trigger).
        for _, buffered_frame in list(self.frame_buffer):
            self.write_frame(buffered_frame)
        self.log("EVENT", f"recording started: {self.event_path}")

    def write_frame(self, frame):
        if self.event_writer is None:
            return
        if (frame.shape[1], frame.shape[0]) != self.event_frame_size:
            frame = cv2.resize(frame, self.event_frame_size)
        self.event_writer.write(frame)
        self.event_frames_written += 1

    def finalize_event(self, reason):
        if self.event_writer is None:
            return
        self.event_writer.release()
        self.event_writer = None
        ended = datetime.now()
        duration = max(0.0, time.monotonic() - (self.event_start or time.monotonic()))
        labels = ";".join(sorted(self.event_labels))
        tids = ";".join(str(t) for t in sorted(self.event_track_ids))
        self.log("EVENT", f"recording finalized ({reason}): {self.event_path}")
        append_csv(
            self.log_path,
            [
                ended.isoformat(timespec="seconds"),
                self.camera["name"],
                str(self.event_path),
                reason,
                labels,
                tids,
                self.event_frames_written,
                f"{duration:.1f}",
            ],
            [
                "end_time",
                "camera",
                "video_path",
                "reason",
                "classes",
                "track_ids",
                "frames_written",
                "event_elapsed_seconds",
            ],
        )
        self.event_start = None
        self.event_path = None
        self.event_frame_size = None
        self.event_frames_written = 0
        self.event_labels = set()
        self.event_track_ids = set()


def main():
    args = parse_args()
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    cfg.setdefault("detection", {})
    cfg.setdefault("tracking", {})
    cfg.setdefault("recording", {})
    if args.model:
        cfg["detection"]["model"] = args.model
    if args.output:
        cfg["recording"]["output"] = args.output
    if args.interval is not None:
        cfg["detection"]["interval"] = args.interval
    if args.conf is not None:
        cfg["detection"]["confidence"] = args.conf

    interval = float(cfg["detection"].get("interval", 2.0))
    confidence = float(cfg["detection"].get("confidence", 0.40))
    if interval <= 0:
        print("Error: detection interval must be positive.", file=sys.stderr)
        return 2
    if not 0 <= confidence <= 1:
        print("Error: confidence must be between 0 and 1.", file=sys.stderr)
        return 2
    model_path = cfg["detection"].get("model")
    if not model_path:
        print("Error: detection.model is required.", file=sys.stderr)
        return 2

    print(f"Loading model: {model_path}")
    try:
        model = YOLO(os.path.expanduser(os.path.expandvars(str(model_path))), task="detect")
    except Exception as exc:
        print(f"Model load failed: {exc}", file=sys.stderr)
        return 1

    if args.list_classes:
        names = model.names
        for cid, name in names.items():
            print(f"{cid}: {name}")
        return 0

    stop_event = threading.Event()
    cfg["_model_lock"] = threading.Lock()
    log_path = Path(cfg.get("recording", {}).get("output", "./recordings")) / "events.csv"
    workers = []
    try:
        for camera in cfg["cameras"]:
            worker = CameraWorker(camera, cfg, model, stop_event, log_path)
            workers.append(worker)
            worker.start()
        print("Bipod Live running. Press Ctrl+C to stop.")
        while any(w.is_alive() for w in workers):
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping workers...")
        stop_event.set()
    finally:
        stop_event.set()
        for worker in workers:
            worker.join(timeout=15)
        print("Bipod Live stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())