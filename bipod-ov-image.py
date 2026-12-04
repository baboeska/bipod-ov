#!/usr/bin/env python3
"""
Batch-sort images into folders based on YOLO/OpenVINO object detections.
Requires: pip install ultralytics openvino opencv-python tqdm supervision

python3 -m pip install --upgrade \
    ultralytics \
    "ultralytics[export-openvino]" \
    openvino \
    opencv-python \
    pillow \
    tqdm \
    supervision

Example:
    python bipod-openvino.py -i ~/Pictures -o ~/Pictures_Sorted \
        -m ./yolo26n_openvino_model/ --mode auto --conf 0.40
"""

import argparse
import csv
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import supervision as sv
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_PATH = "./yolo26s_openvino_model"
DEFAULT_SOURCE = "~/Pictures"
DEFAULT_OUTPUT = "~/Pictures_Sorted"
DEFAULT_CONF = 0.40
DEFAULT_DEVICE = "AUTO"
DEFAULT_MODE = "auto"
DEFAULT_TILE_THRESHOLD = 1000
DEFAULT_TILE_SIZE = 640  # YOLO26 is typically 640x640
DEFAULT_TILE_OVERLAP = 100
DEFAULT_MAX_EDGE = 3840
DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PIXELS = 100_000_000

# If multiple classes are detected, the first matching class here wins.
PRIORITY = [
    "person", "car", "bus", "truck",
    "motorcycle", "bicycle", "train", "boat",
    # Livestock and animals
    "cow", "sheep", "horse", "bird", "dog", "cat",
]
PRIORITY_RANK = {name: idx for idx, name in enumerate(PRIORITY)}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(prog="bipod-openvino")
    parser.add_argument("--input", "-i", default=DEFAULT_SOURCE)
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT)
    parser.add_argument("--conf", "-c", type=float, default=DEFAULT_CONF)
    parser.add_argument("--model", "-m", default=MODEL_PATH)
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument(
        "--mode",
        choices=["resize", "tile", "auto"],
        default=DEFAULT_MODE,
        help="resize: fast; tile: slow, high accuracy; auto: resize small, tile large (default)",
    )
    parser.add_argument(
        "--tile-threshold",
        type=int,
        default=DEFAULT_TILE_THRESHOLD,
        help="in auto mode, tile images larger than this after max-edge clamping (default: 1000)",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=DEFAULT_TILE_SIZE,
        help="tile dimensions (default: 640)",
    )
    parser.add_argument(
        "--tile-overlap",
        type=int,
        default=DEFAULT_TILE_OVERLAP,
        help="tile overlap in pixels (default: 100)",
    )
    parser.add_argument(
        "--max-edge",
        type=int,
        default=DEFAULT_MAX_EDGE,
        help="downscale images larger than this before processing (default: 3840 for 4K)",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="AUTO, CPU, GPU, GPU.0, GPU.1, NPU (case-insensitive for standard device names)",
    )

    return parser.parse_args()


def normalize_device(device_str):
    cleaned = (device_str or "").strip()
    if not cleaned:
        return DEFAULT_DEVICE
    lower = cleaned.lower()
    if lower in {"auto", "cpu", "gpu", "npu"}:
        return lower.upper()
    return cleaned


def pick_primary(detected):
    if not detected:
        return "empty_or_unknown"
    return min(
        detected,
        key=lambda name: (PRIORITY_RANK.get(name, len(PRIORITY_RANK)), name),
    )


def log_failure(log_path, stage, img_path, reason):
    p = Path(log_path)
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        if new:
            w.writerow(["timestamp", "stage", "path", "reason"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), stage, str(img_path), reason])


def is_within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def make_destination(img_path, source_dir, target_folder):
    rel_path = os.path.relpath(img_path, source_dir)
    base_name = os.path.basename(img_path)
    relative_parent = os.path.dirname(rel_path)
    if relative_parent:
        dir_prefix = relative_parent.replace(os.sep, "__")
        stem, extension = os.path.splitext(base_name)
        new_filename = f"{stem}__{dir_prefix}{extension}"
    else:
        new_filename = base_name
    return os.path.join(target_folder, relative_parent, new_filename)


def load_and_validate_image(path, max_bytes=DEFAULT_MAX_BYTES, max_pixels=DEFAULT_MAX_PIXELS):
    p = Path(path)
    try:
        if not p.is_file():
            return None, "not a file"
        size = p.stat().st_size
        if size == 0:
            return None, "empty file"
        if size > max_bytes:
            return None, f"file too large ({size / 1e6:.1f} MB)"

        # Quick header check for pixel-bomb dimensions without decoding full raster in PIL
        with Image.open(p) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                return None, "bad dimensions"
            if w * h > max_pixels:
                return None, f"pixel count exceeds limit ({w}x{h})"

        img = cv2.imread(str(p))
        if img is None or img.size == 0:
            return None, "cv2.imread returned empty image"

        h, w = img.shape[:2]
        if w <= 0 or h <= 0 or w * h > max_pixels:
            return None, f"invalid decoded dimensions ({w}x{h})"

        return img, "ok"
    except Exception as exc:
        return None, f"unreadable: {exc}"


def clamp_long_edge(img, max_edge):
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return img, long_edge

    scale = max_edge / long_edge
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    resized = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    return resized, max(resized.shape[:2])


def build_slicer(model, conf_thresh, device, tile_size, tile_overlap):
    def yolo_predict(arr):
        results = model.predict(arr, conf=conf_thresh, verbose=False, device=device)[0]
        
        # --- ADD THIS CHECK ---
        if results.boxes is None or len(results.boxes) == 0:
            return sv.Detections.empty()
        # ----------------------
            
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


def detect_from_image(img, model, conf_thresh, device, args, yolo_predict, slicer):
    prepared_img, long_edge = clamp_long_edge(img, args.max_edge)

    use_tiles = (
        args.mode == "tile"
        or (args.mode == "auto" and long_edge >= args.tile_threshold)
    )

    detections = slicer(prepared_img) if use_tiles else yolo_predict(prepared_img)

    detected = set()
    if detections.class_id is not None and len(detections.class_id) > 0:
        for cls_id, conf in zip(detections.class_id, detections.confidence):
            if conf >= conf_thresh:
                detected.add(str(model.names[int(cls_id)]))

    return detected


def main():
    args = parse_args()
    device = normalize_device(args.device)

    if args.tile_size <= 0:
        print("Error: tile-size must be positive.", file=sys.stderr)
        return 2
    if args.max_edge <= 0:
        print("Error: max-edge must be positive.", file=sys.stderr)
        return 2
    if not 0 <= args.tile_overlap < args.tile_size:
        print("Error: tile-overlap must be >= 0 and smaller than tile-size.", file=sys.stderr)
        return 2
    if args.tile_threshold <= 0:
        print("Error: tile-threshold must be positive.", file=sys.stderr)
        return 2

    source_dir = os.path.abspath(os.path.expandvars(os.path.expanduser(args.input)))
    output_root = os.path.abspath(os.path.expandvars(os.path.expanduser(args.output)))
    model_path = os.path.abspath(os.path.expandvars(os.path.expanduser(args.model)))

    if is_within(output_root, source_dir):
        print("Error: output directory cannot contain the input directory or be the same directory.", file=sys.stderr)
        return 2
    if not 0.0 <= args.conf <= 1.0:
        print("Error: --conf must be between 0.0 and 1.0.", file=sys.stderr)
        return 2
    if not os.path.isdir(source_dir):
        print(f"Error: source directory does not exist: {source_dir}", file=sys.stderr)
        return 1
    if not os.path.exists(model_path):
        print(f"Error: model path not found: {model_path}", file=sys.stderr)
        return 1

    print(f"--> Loading OpenVINO model: {model_path}")
    try:
        model = YOLO(model_path, task="detect")
    except Exception as exc:
        print(f"Error: could not load model: {exc}", file=sys.stderr)
        return 1

    print(f"Using inference device: {device}")
    yolo_predict, slicer = build_slicer(
        model=model,
        conf_thresh=args.conf,
        device=device,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
    )

    print(f"--> Scanning images in {source_dir}...")
    all_image_paths = []
    for root, dirs, files in os.walk(source_dir):
        dirs[:] = [d for d in dirs if not is_within(os.path.join(root, d), output_root)]
        for filename in files:
            if Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
                all_image_paths.append(os.path.join(root, filename))

    all_image_paths.sort()
    print(f"--> Found {len(all_image_paths)} images to analyze and sort.")
    if not all_image_paths:
        return 0

    if not args.dry_run:
        os.makedirs(output_root, exist_ok=True)
        os.makedirs(os.path.join(output_root, "empty_or_unknown"), exist_ok=True)

    log_path = os.path.join(output_root, "failures.csv")
    summary_path = os.path.join(output_root, "run_summary.txt")

    class_counts = Counter()
    total_detections = 0
    skipped_count = 0
    last_update = time.time()
    pbar = tqdm(all_image_paths, desc="Processing", unit="img")

    for img_path in pbar:
        filename = os.path.basename(img_path)

        img, why = load_and_validate_image(img_path)
        if img is None:
            skipped_count += 1
            print(f"\n[skip] {img_path}: {why}", file=sys.stderr)
            log_failure(log_path, "validate", img_path, why)
            continue

        try:
            detected_objects = detect_from_image(
                img=img,
                model=model,
                conf_thresh=args.conf,
                device=device,
                args=args,
                yolo_predict=yolo_predict,
                slicer=slicer,
            )
        except Exception as exc:
            skipped_count += 1
            print(f"\n[skip] {filename}: inference failed: {exc}", file=sys.stderr)
            log_failure(log_path, "inference", img_path, str(exc))
            continue

        if detected_objects:
            total_detections += 1
            primary_class = pick_primary(detected_objects)
            target_folder = os.path.join(output_root, primary_class)
            class_counts[primary_class] += 1
        else:
            target_folder = os.path.join(output_root, "empty_or_unknown")
            class_counts["empty_or_unknown"] += 1

        dest_path = make_destination(img_path, source_dir, target_folder)

        if not args.dry_run:
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)

            if os.path.exists(dest_path):
                stem, ext = os.path.splitext(dest_path)
                counter = 1
                while os.path.exists(f"{stem}_{counter}{ext}"):
                    counter += 1
                dest_path = f"{stem}_{counter}{ext}"

            try:
                shutil.copy2(img_path, dest_path)
            except Exception as exc:
                skipped_count += 1
                print(f"[copy-fail] {filename}: {exc}", file=sys.stderr)
                log_failure(log_path, "copy", img_path, str(exc))

        if time.time() - last_update > 0.5:
            top_classes = ", ".join(f"{name}:{count}" for name, count in class_counts.most_common(3))
            pbar.set_postfix_str(top_classes)
            last_update = time.time()

    print("\n-- Class summary --")
    for name, count in class_counts.most_common():
        print(f"  {name:20s} {count}")

    if not args.dry_run:
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"Batch Run Summary: {datetime.now().isoformat()}\n")
            f.write(f"Input Directory: {source_dir}\n")
            f.write(f"Output Directory: {output_root}\n")
            f.write(f"Device: {device}\n")
            f.write(f"Total Images Scanned: {len(all_image_paths)}\n")
            f.write(f"Images with Detections: {total_detections}\n")
            f.write(f"Images without Detections: {class_counts['empty_or_unknown']}\n")
            f.write(f"Skipped / Failed Images: {skipped_count}\n\n")
            f.write("Detected Classes:\n")
            for name, count in class_counts.most_common():
                if name != "empty_or_unknown":
                    f.write(f"  - {name}: {count}\n")
        print(f"\nRun summary saved to: {summary_path}")

    print(f"\nAll done! Your files are in: {output_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
