# BIPOD-OV
### Lightweight OpenVINO-Powered Computer Vision Tools

**BIPOD-OV** is a collection of practical AI vision utilities built around **YOLO26s**, **OpenVINO**, and **ByteTrack**.

The project focuses on processing large volumes of images, videos, and live camera streams on ordinary hardware. It is designed for hobbyists, home security, rural properties, wildlife monitoring, workshops, farms, and small businesses that need useful computer vision without requiring expensive enterprise solutions.

The goal is simple:

> **Help humans spend less time watching footage and more time reviewing events.**

---

# Included Applications

## 📷 Bipod Images

Batch image processor with object detection and automatic sorting.

Bipod Images scans image collections, detects objects, and copies images into organized folders based on detected content.

Typical uses:

- Security camera image archives
- Time-lapse photography
- Wildlife camera collections
- MotionEye image events
- Large photo collections requiring categorisation

Features:

- YOLO26s object detection
- OpenVINO acceleration
- Intelligent resize/tile processing
- Automatic class-based sorting
- Duplicate filename protection
- Dry-run mode
- Detailed summary reporting
- Failure logging

Performance:

| Hardware | Approximate Speed |
|-----------|-----------|
| Ryzen 4650U | 5.5 - 6.6 FPS |
| Core i9-13900H | 10 - 13 FPS |
| Intel Iris Xe | 30 - 40 FPS |

All benchmarks performed under WSL on Windows 11.

*Note: Tile mode is approximately 1.5x to 4x slower but detects significantly smaller and more distant objects.*

---

## 🎬 Bipod Video

Batch video processor with event extraction.

Instead of sorting videos, Bipod Video samples frames from recordings, tracks detected objects, and creates searchable logs containing exactly what happened and when.

Typical uses:

- MotionEye archives
- Frigate archives
- Generic NVR exports
- Wildlife recordings
- Security camera footage

Features:

- OpenVINO accelerated inference
- ByteTrack object tracking
- Event database generation
- Cropped object snapshots
- Peak-confidence image selection
- Corruption handling
- CSV event timeline creation
- Video summary reports

Instead of watching 10 hours of footage, users can search a spreadsheet for:

- Person
- Car
- Dog
- Cat
- Bicycle
- Truck

and immediately jump to the relevant timestamp.

---

## 📹 Bipod Live

Real-time AI camera recorder.

Bipod Live monitors live camera streams and records footage only when meaningful activity occurs.

Instead of creating endless recordings of empty driveways, paddocks, workshops, or hallways, Bipod Live records events.

Features:

- Multi-camera support
- Event-triggered recording
- OpenVINO inference
- ByteTrack tracking
- Configurable pre-event buffering
- Stationary-object suppression
- Automatic stream reconnection
- Event logging
- Per-camera recording archives

Typical uses:

- Home security
- Farm monitoring
- Rural properties
- Wildlife observation
- Workshops and sheds
- Small businesses

---

# Quick Install

## Windows

Install Python 3.12 or newer.

Run:

```powershell {preview="false"}
install-bipod-ov.bat
```

Or manually:

```powershell {preview="false"}
python -m venv bipod-yolo26s-ov
.\bipod-yolo26s-ov\Scripts\activate

pip install --upgrade pip

pip install ultralytics "ultralytics[export-openvino]" openvino supervision trackers PyYAML av
```

---

## Linux / Ubuntu / WSL

Quick install:

```bash {preview="false"}
./install-bipod-ov.sh
```

Manual install:

```bash {preview="false"}
sudo apt update
sudo apt install python3-full

python3 -m venv bipod-yolo26s-ov
source bipod-yolo26s-ov/bin/activate

pip install --upgrade pip
pip install ultralytics "ultralytics[export-openvino]" openvino supervision trackers PyYAML av
```

Optional INT8 optimisation:

```bash {preview="false"}
pip install nncf
```

---

# Exporting YOLO26s to OpenVINO

```python {preview="false"}
from ultralytics import YOLO

model = YOLO("yolo26s.pt")
model.export(
    format="openvino",
    imgsz=640,
    nms=False
)
```

This creates:

```text
yolo26s_openvino_model/
```

Point Bipod at the directory, not the XML file.

---

# Usage

## Image Processing

```bash {preview="false"}
python bipod-ov-images.py \
    -i ~/Pictures \
    -o ~/Pictures_Sorted \
    -m ./yolo26s_openvino_model
```

---

## Video Processing

```bash {preview="false"}
python bipod-ov-video.py \
    -i ~/Videos \
    -o ~/Video_Events \
    -m ./yolo26s_openvino_model
```

---

## Live Camera Monitoring

```bash {preview="false"}
python bipod-ov-live.py \
    -c config.yaml
```

---

# OpenVINO GPU Acceleration

BIPOD attempts to use available OpenVINO devices when configured.

Results vary depending on hardware, drivers, WSL configuration, and OpenVINO versions.

Intel integrated graphics often provide substantial improvements over CPU-only inference.

Typical supported hardware includes:

- Intel HD Graphics
- Intel Iris Xe
- Intel Arc
- Modern AVX2-capable Intel CPUs
- Modern AVX2-capable AMD CPUs

If your machine comfortably supports Windows 11 without compatibility bypasses, there is a good chance it will run BIPOD successfully.

---

# Advanced Image Modes

Three processing modes are available:

| Mode | Description |
|--------|--------|
| resize | Fastest. Never tiles images. |
| tile | Slowest. Maximum small-object detection. |
| auto | Automatically chooses resize or tile mode. |

Useful parameters:

```text
--tile-threshold 1000
--tile-size 640
--tile-overlap 100
--max-edge 3840
```

---

# Output Files

## Bipod Images

Creates:

```text
run_summary.txt
failures.csv
```

---

## Bipod Video

Creates:

```text
events.csv
video_summary.csv
snapshots/
failures.csv
```

---

## Bipod Live

Creates:

```text
recordings/
events.csv
camera recordings
```

---

# Requirements

Recommended:

- Python 3.12+
- AVX2 CPU
- 8GB+ RAM
- SSD storage

Supported:

- Windows 10
- Windows 11
- Ubuntu
- Debian-based Linux distributions
- Windows Subsystem for Linux (WSL)

---

# Disclaimer

This project is supplied without warranty.

Computer vision is complicated. Video decoding is complicated. Cameras are complicated.

Some hardware, drivers, codecs, or camera streams may not behave exactly as expected.

If something breaks:

- Raise a GitHub issue.
- Consult your favourite AI.
- Experiment.
- Learn something new.

That's how this project was built.

---

# Acknowledgements

Many thanks to:

- Ultralytics
- OpenVINO
- ByteTrack
- DeepSeek
- Copilot
- ChatGPT
- Gemini
- Gemma
- Google Search AI

for helping make modern computer vision more accessible.

---

# Share and Share Alike

If you build something useful with BIPOD-OV, improve it, optimise it, or adapt it for your own use case, please consider sharing your work and helping the next person save a little time.

Good luck and happy detecting.
