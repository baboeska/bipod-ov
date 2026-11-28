#!/usr/bin/env python3
"""
Video event extractor using YOLO/OpenVINO.
Requires: pip install ultralytics openvino opencv-python tqdm supervision av trackers

Example:
    python bipod-video-ov.py -i ~/Videos -o ~/Video_Events \
        -m ./yolo26s_openvino_model/ --sample-sec 2.0
"""

import os
import sys
import csv
import argparse
import av
import supervision as sv
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from trackers import ByteTrackTracker

# --- CONFIGURATION ---
MODEL_PATH = "./yolo26s_openvino_model"
DEFAULT_SOURCE = "~/Videos"
DEFAULT_OUTPUT = "~/Video_Events"
DEFAULT_CONF = 0.40
DEFAULT_SAMPLE_SEC = 2.0
DEFAULT_DEVICE = "cpu" # Change to "GPU" if your OpenVINO has iGPU support set up

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".mjpg"}

def parse_args():
    parser = argparse.ArgumentParser(prog="bipod-video-ov")
    parser.add_argument("--input", "-i", default=DEFAULT_SOURCE, help="Source directory of videos")
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT, help="Destination for CSV logs")
    parser.add_argument("--model", "-m", default=MODEL_PATH, help="Path to OpenVINO model directory")
    parser.add_argument("--conf", "-c", type=float, default=DEFAULT_CONF, help="Confidence threshold")
    parser.add_argument("--sample-sec", type=float, default=DEFAULT_SAMPLE_SEC, help="Process 1 frame every X seconds (default: 2.0)")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Inference device: cpu, GPU, etc.")
    return parser.parse_args()


def log_failure(log_path, video_path, reason):
    p = Path(log_path)
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "video_file", "reason"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), str(video_path), reason])


def process_video(video_path, model, conf_thresh, sample_sec, device):
    """Returns a list of event dictionaries for a single video."""
    events = []
    
    try:
        container = av.open(video_path)
        stream = container.streams.video[0]
    except Exception as e:
        raise ValueError(f"FFmpeg failed to open video: {e}")

    # Calculate how many frames to skip based on the video's native FPS
    native_fps = float(stream.average_rate)
    frames_to_skip = max(1, int(native_fps * sample_sec))
    
    # ByteTrack groups detections over time. frame_rate matches our sampling rate.
    tracker = ByteTrackTracker(frame_rate=max(1, int(1/sample_sec)))
    
    active_tracks = {}
    frame_idx = 0

    try:
        for frame in container.decode(video=0):
            if frame_idx % frames_to_skip != 0:
                frame_idx += 1
                continue
            
            img = frame.to_ndarray(format="bgr24")
            timestamp_sec = float(frame.time) # Exact time in video

            # 1. Run OpenVINO inference
            results = model.predict(img, conf=conf_thresh, device=device, verbose=False)[0]
            
            # 2. Convert Ultralytics Results -> supervision Detections
            if results.boxes is None or len(results.boxes) == 0:
                detections = sv.Detections.empty()
            else:
                detections = sv.Detections(
                    xyxy=results.boxes.xyxy.cpu().numpy(),
                    confidence=results.boxes.conf.cpu().numpy(),
                    class_id=results.boxes.cls.cpu().numpy().astype(int)
                )
            
            # 3. Update Tracker
            detections = tracker.update(detections)
            
            if detections.tracker_id is None:
                frame_idx += 1
                continue

            for conf, cls_id, track_id in zip(
                detections.confidence, detections.class_id, detections.tracker_id
            ):
                track_id = int(track_id)
                class_name = model.names[int(cls_id)]

                if track_id not in active_tracks:
                    active_tracks[track_id] = {
                        "class_name": str(class_name),
                        "start_time": timestamp_sec,
                        "last_seen": timestamp_sec,
                        "peak_conf": float(conf),
                    }
                else:
                    active_tracks[track_id]["last_seen"] = timestamp_sec
                    active_tracks[track_id]["peak_conf"] = max(
                        active_tracks[track_id]["peak_conf"], float(conf)
                    )

            frame_idx += 1

    except Exception as e:
        raise ValueError(f"Error during frame decoding: {e}")

    # Format the final events
    for track_id, t in active_tracks.items():
        duration = t["last_seen"] - t["start_time"]
        events.append({
            "video_file": os.path.basename(video_path),
            "class_name": t["class_name"],
            "start_time_sec": round(t["start_time"], 2),
            "end_time_sec": round(t["last_seen"], 2),
            "duration_sec": round(duration, 2),
            "peak_confidence": round(t["peak_conf"], 2),
            "track_id": track_id,
        })
        
    return events


def main():
    args = parse_args()
    source_dir = os.path.abspath(os.path.expandvars(os.path.expanduser(args.input)))
    output_root = os.path.abspath(os.path.expandvars(os.path.expanduser(args.output)))
    model_path = os.path.abspath(os.path.expandvars(os.path.expanduser(args.model)))

    if not os.path.isdir(source_dir):
        print(f"Error: source directory does not exist: {source_dir}", file=sys.stderr)
        return 1
    if not os.path.exists(model_path):
        print(f"Error: model path not found: {model_path}", file=sys.stderr)
        return 1

    os.makedirs(output_root, exist_ok=True)
    CSV_OUT = os.path.join(output_root, "events.csv")
    CSV_ERR = os.path.join(output_root, "failures.csv")

    print(f"--> Loading OpenVINO model: {model_path}")
    try:
        model = YOLO(model_path, task="detect")
    except Exception as exc:
        print(f"Error: could not load model: {exc}", file=sys.stderr)
        return 1

    print(f"--> Scanning for videos in {source_dir}...")
    all_videos = []
    for root, _, files in os.walk(source_dir):
        for f in files:
            if Path(f).suffix.lower() in VIDEO_EXTENSIONS:
                all_videos.append(os.path.join(root, f))
    
    if not all_videos:
        print("No videos found.")
        return 0

    print(f"--> Found {len(all_videos)} videos. Sampling 1 frame every {args.sample_sec}s on device '{args.device}'.")

    # Set up the CSV writer (Append mode so we don't overwrite previous runs)
    file_exists = os.path.exists(CSV_OUT)
    csv_file = open(CSV_OUT, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "video_file", "class_name", "start_time_sec", "end_time_sec", 
        "duration_sec", "peak_confidence", "track_id"
    ])
    if not file_exists:
        writer.writeheader()

    for vid_path in tqdm(all_videos, desc="Processing Videos", unit="vid"):
        try:
            events = process_video(vid_path, model, args.conf, args.sample_sec, args.device)
            for event in events:
                writer.writerow(event)
            csv_file.flush() # Ensure data is saved immediately per video
        except Exception as e:
            print(f"\n[skip] {os.path.basename(vid_path)}: {e}", file=sys.stderr)
            log_failure(CSV_ERR, vid_path, str(e))

    csv_file.close()
    print(f"\nAll done! Events saved to: {CSV_OUT}")
    if os.path.exists(CSV_ERR):
        print(f"Failures logged to: {CSV_ERR}")


if __name__ == "__main__":
    sys.exit(main())
