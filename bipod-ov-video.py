#!/usr/bin/env python3
"""
Video event extractor using YOLO/OpenVINO.
Requires: pip install ultralytics openvino opencv-python tqdm supervision av trackers

Example:
    python bipod-video-ov.py -i ~/Videos -o ~/Video_Events \
        -m ./yolo26s_openvino_model/ --sample-sec 2.0
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import av
import cv2
import supervision as sv
from tqdm import tqdm
from trackers import ByteTrackTracker
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_PATH = "./yolo26s_openvino_model"
DEFAULT_SOURCE = "~/Videos"
DEFAULT_OUTPUT = "~/Video_Events"
DEFAULT_CONF = 0.40
DEFAULT_SAMPLE_SEC = 2.0
DEFAULT_DEVICE = "cpu"

# Class priority: first matching class wins.
PRIORITY = [
    "person", "car", "bus", "truck",
    "motorcycle", "bicycle", "train", "boat",
    # Livestock and animals
    "cow", "sheep", "horse", "bird", "dog", "cat"
]

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".mjpg"}


def pick_primary(detected):
    """Choose the highest-priority detected class."""
    for class_name in PRIORITY:
        if class_name in detected:
            return class_name
    return sorted(detected)[0] if detected else "empty_or_unknown"


def is_within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def parse_args():
    parser = argparse.ArgumentParser(prog="bipod-video-ov")
    parser.add_argument("--input", "-i", default=DEFAULT_SOURCE)
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT)
    parser.add_argument("--model", "-m", default=MODEL_PATH)
    parser.add_argument("--conf", "-c", type=float, default=DEFAULT_CONF)
    parser.add_argument(
        "--sample-sec", type=float, default=DEFAULT_SAMPLE_SEC,
        help="Process 1 frame every X seconds"
    )
    parser.add_argument(
        "--device", default=DEFAULT_DEVICE,
        help="Inference device: cpu, GPU"
    )
    parser.add_argument(
        "--mode", choices=["resize", "tile", "auto"], default="auto",
        help="resize: fast; tile: slow/high accuracy; auto: resize small, tile large"
    )
    parser.add_argument(
        "--tile-threshold", type=int, default=1000,
        help="Tile frames larger than this in auto mode"
    )
    parser.add_argument(
        "--tile-size", type=int, default=640,
        help="Tile dimensions"
    )
    parser.add_argument(
        "--tile-overlap", type=int, default=100,
        help="Tile overlap in pixels"
    )
    parser.add_argument(
        "--max-edge", type=int, default=1920,
        help="Downscale frames larger than this before processing"
    )
    return parser.parse_args()


def log_failure(log_path, video_path, reason):
    p = Path(log_path)
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "video_file", "reason"])
        w.writerow([
            datetime.now().isoformat(timespec="seconds"),
            str(video_path),
            reason,
        ])


def build_slicer(model, conf_thresh, device, tile_size, tile_overlap):
    def yolo_predict(arr):
        results = model.predict(
            arr, conf=conf_thresh, device=device, verbose=False
        )[0]

        if results.boxes is None or len(results.boxes) == 0:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=results.boxes.xyxy.cpu().numpy(),
            confidence=results.boxes.conf.cpu().numpy(),
            class_id=results.boxes.cls.cpu().numpy().astype(int),
        )

    slicer = sv.InferenceSlicer(
        callback=yolo_predict,
        slice_wh=(tile_size, tile_size),
        overlap_wh=(tile_overlap, tile_overlap),
        overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
    )
    return yolo_predict, slicer


def predict_frame(img, args, yolo_predict, slicer):
    """Handles max-edge downscaling and tiling. Returns detections and image."""
    long_edge = max(img.shape[:2])

    if long_edge > args.max_edge:
        scale = args.max_edge / long_edge
        new_size = (
            max(1, int(img.shape[1] * scale)),
            max(1, int(img.shape[0] * scale)),
        )
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
        long_edge = max(img.shape[:2])

    use_tiles = (
        args.mode == "tile"
        or (args.mode == "auto" and long_edge >= args.tile_threshold)
    )

    if use_tiles:
        return slicer(img), img

    return yolo_predict(img), img
def process_video(video_path, args, snapshot_dir, yolo_predict, slicer, class_names):
    """
    Process one video: detect + track, and write ONE highest-confidence
    cropped snapshot PER TRACK (not per video).
    """
    video_basename = os.path.basename(video_path)
    video_stem = Path(video_basename).stem
    active_tracks = {}

    with av.open(video_path) as container:
        try:
            stream = container.streams.video[0]
        except Exception as e:
            raise ValueError(f"FFmpeg failed to find a video stream: {e}")

        if stream.average_rate is None:
            raise ValueError("Could not determine the video's average frame rate")

        native_fps = float(stream.average_rate)
        if native_fps <= 0:
            raise ValueError(f"Invalid video frame rate: {native_fps}")

        frames_to_skip = max(1, round(native_fps * args.sample_sec))
        sampled_fps = max(1, round(native_fps / frames_to_skip))
        tracker = ByteTrackTracker(frame_rate=sampled_fps)

        frame_idx = 0

        try:
            for frame in container.decode(video=0):
                if frame_idx % frames_to_skip != 0:
                    frame_idx += 1
                    continue

                img = frame.to_ndarray(format="bgr24")
                timestamp_sec = (
                    float(frame.time)
                    if frame.time is not None
                    else frame_idx / native_fps
                )

                detections, proc_img = predict_frame(img, args, yolo_predict, slicer)
                detections = tracker.update(detections)

                if detections.tracker_id is not None:
                    for xyxy, conf, cls_id, track_id in zip(
                        detections.xyxy,
                        detections.confidence,
                        detections.class_id,
                        detections.tracker_id,
                    ):
                        track_id = int(track_id)
                        cls_idx = int(cls_id)
                        class_name = str(class_names.get(cls_idx, cls_idx))
                        conf_float = float(conf)

                        # ---- per-track bookkeeping -----------------------
                        if track_id not in active_tracks:
                            # Register the track. peak_conf starts at -1 so the
                            # very first observation always takes the snapshot
                            # path (equivalent to old is_new_peak=True on create).
                            active_tracks[track_id] = {
                                "class_name": class_name,   # locked in at first sight
                                "start_time": timestamp_sec,
                                "last_seen":  timestamp_sec,
                                "peak_conf":  -1.0,
                                "peak_time":  timestamp_sec,
                                "snapshot_file": "",
                            }

                        track = active_tracks[track_id]
                        track["last_seen"] = timestamp_sec

                        # Only (re)write the snapshot when this frame is the
                        # highest-confidence view of THIS track so far.
                        if conf_float > track["peak_conf"]:
                            track["peak_conf"] = conf_float
                            track["peak_time"] = timestamp_sec

                            x1, y1, x2, y2 = map(int, xyxy)
                            pad_x = int((x2 - x1) * 0.1)
                            pad_y = int((y2 - y1) * 0.1)

                            cx1 = max(0, x1 - pad_x)
                            cy1 = max(0, y1 - pad_y)
                            cx2 = min(proc_img.shape[1], x2 + pad_x)
                            cy2 = min(proc_img.shape[0], y2 + pad_y)

                            crop = proc_img[cy1:cy2, cx1:cx2]
                            if crop.size > 0:
                                # Use the STORED class_name so the filename
                                # stays stable even if the model flips labels
                                # mid-track (avoids duplicate per-class files).
                                snap_name = (
                                    f"{video_stem}"
                                    f"_track{track_id}_{track['class_name']}.jpg"
                                )
                                snap_path = os.path.join(snapshot_dir, snap_name)
                                # Only claim the snapshot if the write succeeded.
                                if cv2.imwrite(snap_path, crop):
                                    track["snapshot_file"] = snap_name

                frame_idx += 1

        except Exception as e:
            raise RuntimeError(f"Error decoding frames in {video_basename}: {e}")

    # ---- build per-track events (unchanged output schema) ----
    class_counts = Counter()
    for data in active_tracks.values():
        class_counts[data["class_name"]] += 1

    video_primary_class = pick_primary(set(class_counts.keys()))

    events = []
    for track_id, data in active_tracks.items():
        start_sec = round(float(data["start_time"]), 3)
        end_sec   = round(float(data["last_seen"]),  3)
        events.append({
            "video_file": video_basename,
            "video_primary_class": video_primary_class,
            "class_name": data["class_name"],
            "start_time_sec": start_sec,
            "end_time_sec":   end_sec,
            "duration_sec":   round(max(0.0, end_sec - start_sec), 3),
            "peak_confidence": round(float(data["peak_conf"]), 4),
            "track_id": track_id,
            "snapshot_file": data["snapshot_file"],
        })

    summary = {
        "video_file": video_basename,
        "primary_class": video_primary_class,
        "total_unique_objects": len(active_tracks),
        "class_counts": dict(class_counts),
    }

    return events, summary


def main():
    args = parse_args()
    if args.sample_sec <= 0:
        print("Error: --sample-sec must be greater than zero.", file=sys.stderr)
        return 2
    if args.tile_size <= 0 or args.max_edge <= 0 or args.tile_threshold <= 0:
        print("Error: tile-size, max-edge, and tile-threshold must be positive.", file=sys.stderr)
        return 2
    if not 0 <= args.tile_overlap < args.tile_size:
        print("Error: tile-overlap must be >= 0 and smaller than tile-size.", file=sys.stderr)
        return 2

    cumulative_counts = Counter()
    source_dir = os.path.abspath(os.path.expanduser(args.input))
    output_root = os.path.abspath(os.path.expanduser(args.output))
    model_path = os.path.abspath(os.path.expanduser(args.model))

    if is_within(output_root, source_dir):
        print("Error: output directory cannot be inside the input directory.", file=sys.stderr)
        return 2
    if not os.path.isdir(source_dir):
        print(f"Error: source directory does not exist: {source_dir}", file=sys.stderr)
        return 1
    if not os.path.exists(model_path):
        print(f"Error: model path not found: {model_path}", file=sys.stderr)
        return 1

    snapshot_dir = os.path.join(output_root, "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)

    csv_out = os.path.join(output_root, "events.csv")
    csv_sum = os.path.join(output_root, "video_summary.csv")
    csv_err = os.path.join(output_root, "failures.csv")

    print(f"--> Loading OpenVINO model: {model_path}")
    model = YOLO(model_path, task="detect")
    class_names = {int(k): v for k, v in model.names.items()}

    yolo_predict, slicer = build_slicer(
        model=model,
        conf_thresh=args.conf,
        device=args.device,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
    )

    print(f"--> Scanning for videos in {source_dir}...")
    all_videos = []
    for root, dirs, files in os.walk(source_dir):
        dirs[:] = [d for d in dirs if not is_within(os.path.join(root, d), output_root)]
        for f in files:
            if Path(f).suffix.lower() in VIDEO_EXTENSIONS:
                all_videos.append(os.path.join(root, f))

    all_videos.sort()
    print(
        f"--> Found {len(all_videos)} videos. "
        f"Mode: {args.mode}, Sample: {args.sample_sec}s"
    )

    file_exists = os.path.exists(csv_out)
    csv_file = open(csv_out, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "video_file", "video_primary_class", "class_name",
        "start_time_sec", "end_time_sec", "duration_sec",
        "peak_confidence", "track_id", "snapshot_file",
    ])
    if not file_exists:
        writer.writeheader()

    summary_exists = os.path.exists(csv_sum)
    summary_file = open(csv_sum, "a", newline="", encoding="utf-8")
    summary_writer = csv.DictWriter(summary_file, fieldnames=[
        "video_file", "primary_class", "total_unique_objects", "class_counts",
    ])
    if not summary_exists:
        summary_writer.writeheader()

    try:
        pbar = tqdm(all_videos, desc="Processing Videos", unit="vid")

        for vid_path in pbar:
            try:
                events, summary = process_video(
                    vid_path, args, snapshot_dir, yolo_predict, slicer, class_names
                )

                for event in events:
                    writer.writerow(event)
                csv_file.flush()

                summary_writer.writerow({
                    "video_file": summary["video_file"],
                    "primary_class": summary["primary_class"],
                    "total_unique_objects": summary["total_unique_objects"],
                    "class_counts": json.dumps(
                        summary["class_counts"], sort_keys=True
                    ),
                })
                cumulative_counts.update(summary["class_counts"])
                summary_file.flush()

                running_total = sum(cumulative_counts.values())
                running_text = ", ".join(
                    f"{name}:{count}"
                    for name, count in cumulative_counts.most_common()
                )
                pbar.set_postfix_str(
                    f"video={summary['primary_class']} "
                    f"({summary['total_unique_objects']}) | "
                    f"total={running_total} | {running_text}"
                )

            except Exception as e:
                print(
                    f"\n[skip] {os.path.basename(vid_path)}: {e}",
                    file=sys.stderr,
                )
                log_failure(csv_err, vid_path, str(e))

    finally:
        csv_file.close()
        summary_file.close()

    print(f"\nAll done! Events saved to: {csv_out}")
    print(f"Video summaries saved to: {csv_sum}")
    print(f"Snapshots saved to: {snapshot_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
