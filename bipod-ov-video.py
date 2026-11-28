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
import cv2
import supervision as sv
from trackers import ByteTrackTracker
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_PATH = "./yolo26s_openvino_model"
DEFAULT_SOURCE = "~/Videos"
DEFAULT_OUTPUT = "~/Video_Events"
DEFAULT_CONF = 0.40
DEFAULT_SAMPLE_SEC = 2.0
DEFAULT_DEVICE = "cpu"

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".mjpg"}

def parse_args():
    parser = argparse.ArgumentParser(prog="bipod-video-ov")
    parser.add_argument("--input", "-i", default=DEFAULT_SOURCE)
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT)
    parser.add_argument("--model", "-m", default=MODEL_PATH)
    parser.add_argument("--conf", "-c", type=float, default=DEFAULT_CONF)
    parser.add_argument("--sample-sec", type=float, default=DEFAULT_SAMPLE_SEC, help="Process 1 frame every X seconds")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Inference device: cpu, GPU")
    
    parser.add_argument("--mode", choices=["resize", "tile", "auto"], default="auto",
        help="resize: fast; tile: slow/high accuracy; auto: resize small, tile large (default)")
    parser.add_argument("--tile-threshold", type=int, default=1000, help="Tile frames larger than this in auto mode")
    parser.add_argument("--tile-size", type=int, default=640, help="Tile dimensions")
    parser.add_argument("--tile-overlap", type=int, default=100, help="Tile overlap in pixels")
    parser.add_argument("--max-edge", type=int, default=1920, help="Downscale frames larger than this before processing")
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

def predict_frame(img, model, conf_thresh, args):
    """Handles max-edge downscaling and tiling. Returns detections and the processed image."""
    long_edge = max(img.shape[:2])
    
    if long_edge > args.max_edge:
        scale = args.max_edge / long_edge
        new_size = (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale)))
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
        long_edge = args.max_edge

    def yolo_predict(arr):
        results = model.predict(arr, conf=conf_thresh, device=args.device, verbose=False)[0]
        if results.boxes is None or len(results.boxes) == 0:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=results.boxes.xyxy.cpu().numpy(),
            confidence=results.boxes.conf.cpu().numpy(),
            class_id=results.boxes.cls.cpu().numpy().astype(int)
        )

    use_tiles = False
    if args.mode == "tile":
        use_tiles = True
    elif args.mode == "auto" and long_edge >= args.tile_threshold:
        use_tiles = True

    if use_tiles:
        slicer = sv.InferenceSlicer(
            callback=yolo_predict,
            slice_wh=(args.tile_size, args.tile_size),
            overlap_wh=(args.tile_overlap, args.tile_overlap),
            overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
        )
        return slicer(img), img
    else:
        return yolo_predict(img), img

def process_video(video_path, model, args, snapshot_dir):
    events = []
    video_basename = os.path.basename(video_path)
    
    with av.open(video_path) as container:
        try:
            stream = container.streams.video[0]
        except Exception as e:
            raise ValueError(f"FFmpeg failed to find a video stream: {e}")

        native_fps = float(stream.average_rate)
        frames_to_skip = max(1, int(native_fps * args.sample_sec))
        tracker = ByteTrackTracker(frame_rate=max(1, int(1.0 / args.sample_sec)))
        
        active_tracks = {}
        frame_idx = 0

        try:
            for frame in container.decode(video=0):
                if frame_idx % frames_to_skip != 0:
                    frame_idx += 1
                    continue
                
                img = frame.to_ndarray(format="bgr24")
                timestamp_sec = float(frame.time)

                # Returns detections AND the image the model actually saw (in case it was downscaled)
                detections, proc_img = predict_frame(img, model, args.conf, args)
                detections = tracker.update(detections)
                
                if detections.tracker_id is not None:
                    for xyxy, conf, cls_id, track_id in zip(
                        detections.xyxy, detections.confidence, 
                        detections.class_id, detections.tracker_id
                    ):
                        track_id = int(track_id)
                        class_name = model.names[int(cls_id)]
                        conf_float = float(conf)

                        is_new_peak = False
                        if track_id not in active_tracks:
                            active_tracks[track_id] = {
                                "class_name": str(class_name),
                                "start_time": timestamp_sec,
                                "last_seen": timestamp_sec,
                                "peak_conf": conf_float,
                                "snapshot_file": "",
                            }
                            is_new_peak = True
                        else:
                            active_tracks[track_id]["last_seen"] = timestamp_sec
                            if conf_float > active_tracks[track_id]["peak_conf"]:
                                active_tracks[track_id]["peak_conf"] = conf_float
                                is_new_peak = True

                        # If this is the best view of the object so far, save a snapshot crop
                        if is_new_peak:
                            x1, y1, x2, y2 = map(int, xyxy)
                            # Add 10% padding
                            pad_x = int((x2 - x1) * 0.1)
                            pad_y = int((y2 - y1) * 0.1)
                            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                            cx2, cy2 = min(proc_img.shape[1], x2 + pad_x), min(proc_img.shape[0], y2 + pad_y)
                            
                            crop = proc_img[cy1:cy2, cx1:cx2]
                            if crop.size > 0:
                                snap_name = f"{os.path.splitext(video_basename)[0]}_track{track_id}_{class_name}.jpg"
                                snap_path = os.path.join(snapshot_dir, snap_name)
                                cv2.imwrite(snap_path, crop)
                                active_tracks[track_id]["snapshot_file"] = snap_name

                frame_idx += 1
        except Exception as e:
            raise ValueError(f"Error during frame decoding: {e}")

    for track_id, t in active_tracks.items():
        duration = t["last_seen"] - t["start_time"]
        events.append({
            "video_file": video_basename,
            "class_name": t["class_name"],
            "start_time_sec": round(t["start_time"], 2),
            "end_time_sec": round(t["last_seen"], 2),
            "duration_sec": round(duration, 2),
            "peak_confidence": round(t["peak_conf"], 2),
            "track_id": track_id,
            "snapshot_file": t["snapshot_file"],
        })
        
    return events

def main():
    args = parse_args()
    source_dir = os.path.abspath(os.path.expanduser(args.input))
    output_root = os.path.abspath(os.path.expanduser(args.output))
    model_path = os.path.abspath(os.path.expanduser(args.model))
    
    snapshot_dir = os.path.join(output_root, "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)
    
    CSV_OUT = os.path.join(output_root, "events.csv")
    CSV_ERR = os.path.join(output_root, "failures.csv")

    print(f"--> Loading OpenVINO model: {model_path}")
    model = YOLO(model_path, task="detect")

    print(f"--> Scanning for videos in {source_dir}...")
    all_videos = []
    for root, _, files in os.walk(source_dir):
        for f in files:
            if Path(f).suffix.lower() in VIDEO_EXTENSIONS:
                all_videos.append(os.path.join(root, f))
    
    print(f"--> Found {len(all_videos)} videos. Mode: {args.mode}, Sample: {args.sample_sec}s")

    file_exists = os.path.exists(CSV_OUT)
    csv_file = open(CSV_OUT, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "video_file", "class_name", "start_time_sec", "end_time_sec", 
        "duration_sec", "peak_confidence", "track_id", "snapshot_file"
    ])
    if not file_exists:
        writer.writeheader()

    for vid_path in tqdm(all_videos, desc="Processing Videos", unit="vid"):
        try:
            events = process_video(vid_path, model, args, snapshot_dir)
            for event in events:
                writer.writerow(event)
            csv_file.flush()
        except Exception as e:
            print(f"\n[skip] {os.path.basename(vid_path)}: {e}", file=sys.stderr)
            log_failure(CSV_ERR, vid_path, str(e))

    csv_file.close()
    print(f"\nAll done! Events saved to: {CSV_OUT}")
    print(f"Snapshots saved to: {snapshot_dir}")

if __name__ == "__main__":
    sys.exit(main())
