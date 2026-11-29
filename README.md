<img width="832" height="448" alt="bipodlogo" src="https://github.com/user-attachments/assets/eeed8851-f2db-4d00-a4bc-cf42db2e6fc7" />
<img width="832" height="448" alt="bipodlogo" src="https://github.com/user-attachments/assets/420288c8-3568-4dff-8eb8-dd511e9bd650" />

# BIPOD-OV

## Lightweight OpenVINO-Powered Computer Vision Tools

**BIPOD-OV** is a collection of practical computer vision utilities built around **YOLO26s**, **OpenVINO**, and **ByteTrack**.

The project focuses on processing large collections of images, videos, and live camera streams on ordinary hardware. It is designed for hobbyists, home security, rural properties, farms, workshops, wildlife monitoring, and small businesses that need useful AI-assisted vision without requiring expensive enterprise solutions.

The goal is simple:

> **Help humans spend less time watching footage and more time reviewing events.**

Whether you're sorting thousands of wildlife photos, searching security footage for a vehicle, or monitoring multiple cameras in real time, BIPOD aims to turn hours of video into searchable information.

---

# Included Applications

## 📷 Bipod Images

**Batch image processing with automatic object-based sorting.**

Bipod Images scans image collections, detects objects, and copies images into organised folders based on detected content.

### Typical Uses

- Security camera image archives
- Time-lapse photography
- Wildlife camera collections
- MotionEye image events
- Large photo libraries requiring categorisation

### Features

- YOLO26s object detection
- OpenVINO-accelerated inference
- Intelligent resize and tile processing
- Automatic class-based sorting
  <img width="1353" height="441" alt="picturedsorted" src="[https://github.com/user-attachments/assets/53f618b4-58c8-440b-a6c5-9711d8a22b4e](https://github.com/user-attachments/assets/53f618b4-58c8-440b-a6c5-9711d8a22b4e)" />
- Duplicate filename protection
- Dry-run mode
- Detailed summary reporting
- Failure logging

### Performance

| Hardware | Approximate Speed |
|-----------|-----------|
| Ryzen 5 4650U | 5.5 - 6.6 FPS |
| Core i9-13900H | 10 - 13 FPS |
| Intel Iris Xe | 30 - 40 FPS |

*Benchmarks performed under WSL on Windows 11.*

> Tile mode is approximately 1.5x to 4x slower than resize mode but significantly improves detection of small and distant objects.

<img width="1536" height="1024" alt="resizevstile" src="[https://github.com/user-attachments/assets/57c86b72-a8eb-4f52-a8e0-2f7b7955f151](https://github.com/user-attachments/assets/57c86b72-a8eb-4f52-a8e0-2f7b7955f151)" />

---

## 🎬 Bipod Video

**Batch video processing with AI-powered event extraction.**

Rather than sorting recordings into folders, Bipod Video samples frames, tracks detected objects, and generates searchable timelines describing what occurred and when.

### Typical Uses

- MotionEye archives
- Frigate archives
- Generic NVR exports
- Wildlife recordings
- Security camera footage

### Features

- OpenVINO-accelerated inference
- ByteTrack object tracking
- Event database generation
- Cropped object snapshots
 <img width="700" height="280" alt="snapshots" src="[https://github.com/user-attachments/assets/68626f62-b517-480e-b41c-2cd378a60c42](https://github.com/user-attachments/assets/68626f62-b517-480e-b41c-2cd378a60c42)" />
- Peak-confidence image selection
- Corruption handling
- CSV event timeline creation
- Video summary reports
 <img width="1343" height="153" alt="csv_values" src="[https://github.com/user-attachments/assets/73b095b7-d3d2-4cd8-8e31-384b77318ec3](https://github.com/user-attachments/assets/73b095b7-d3d2-4cd8-8e31-384b77318ec3)" />


Instead of manually watching ten hours of footage, users can search for:

- Person
- Car
- Dog
- Cat
- Bicycle
- Truck

and immediately jump to the relevant timestamp.

---

## 📹 Bipod Live

**Multi-camera real-time AI event recording and monitoring.**

Bipod Live monitors live camera streams and records footage only when meaningful activity occurs.

Instead of endlessly recording empty driveways, paddocks, workshops, or hallways, Bipod Live captures events with bounded pre-event buffers, crash-safe recording, automatic recovery, SQLite indexing, and CSV track logging for later review.

### Typical Uses

- Home security
- Farm monitoring
- Rural properties
- Wildlife observation
- Workshops and sheds
- Small businesses

### Key Features

- Multi-camera monitoring
- <img width="1876" height="280" alt="livecamstatus" src="[https://github.com/user-attachments/assets/81ae8fef-10ee-4b6f-b72d-04758d9ec9a4](https://github.com/user-attachments/assets/81ae8fef-10ee-4b6f-b72d-04758d9ec9a4)" />
- OpenVINO-accelerated inference
- ByteTrack object tracking
- Pre-event buffering
- Event-based recording
- <img width="1380" height="550" alt="eventvideos" src="[https://github.com/user-attachments/assets/808bd7b9-6b9f-43ca-8d42-7fe702e7beb0](https://github.com/user-attachments/assets/808bd7b9-6b9f-43ca-8d42-7fe702e7beb0)" />
- SQLite event indexing
- <img width="1451" height="370" alt="events" src="[https://github.com/user-attachments/assets/4885038a-ce47-47ec-9583-e854f48b87af](https://github.com/user-attachments/assets/4885038a-ce47-47ec-9583-e854f48b87af)" />
- Completed object track CSV logging (`tracks.csv`) flushed on track expiry, camera/inference resets, or clean shutdown
- Partial `.mp4` recovery and `.protect` file preservation
- Automatic crash recovery
- Disk quota and retention management
- Health monitoring and watchdog support

### Architecture

**Camera Workers (`bipod-camera-<name>`)**

- Isolated child processes
- RTSP and OpenCV stream support
- HTTP MJPEG support
- Automatic stream reconnection
- Frozen-frame detection
- Frame publishing

**Inference Worker (`bipod-inference`)**

- Single shared detection model
- Multi-camera processing
- Automatic image tiling
- Non-Maximum Suppression (NMS)
- Class filtering
- Independent ByteTrack trackers per camera

**Supervisor & Recorder (Main Process)**

- Event recording management
- Pre-event ring buffers
- SQLite WAL event indexing
- Track ledger and CSV export (`tracks.csv`)
- Retention and quota management
- Health reporting
- systemd watchdog integration

---

# Quick Installation

## Windows

Install **Python 3.12 or newer**.

Run:

```bat {preview="false"}
install-bipod-ov.bat
```

Or install manually:

```powershell {preview="false"}
python -m venv bipod-yolo26s-ov
.\bipod-yolo26s-ov\Scripts\activate

pip install --upgrade pip

pip install ultralytics "ultralytics[export-openvino]" openvino supervision trackers PyYAML av opencv-python tqdm
```

## Linux / Ubuntu / WSL

Quick install:

```bash {preview="false"}
./install-bipod-ov.sh
```

Install operating system dependencies:

```bash {preview="false"}
sudo apt update
sudo apt install -y python3-venv python3-pip ffmpeg libgl1 chrony
```

Create a virtual environment and install Python packages:

```bash {preview="false"}
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip

pip install numpy opencv-python-headless PyYAML ultralytics openvino supervision trackers psutil av
```

> On headless Linux systems, use `opencv-python-headless` rather than `opencv-python` and avoid installing both into the same virtual environment.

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

```text {preview="false"}
yolo26s_openvino_model/
```

Point BIPOD at the **directory**, not the XML file.

---

# Usage

## Image Processing

```bash {preview="false"}
python bipod-ov-images.py \
    -i ~/Pictures \
    -o ~/Pictures_Sorted \
    -m ./yolo26s_openvino_model
```

## Video Processing

```bash {preview="false"}
python bipod-ov-video.py \
    -i ~/Videos \
    -o ~/Video_Events \
    -m ./yolo26s_openvino_model
```

## Live Camera Monitoring

```bash {preview="false"}
python bipod-live-420g.py \
    -c bipod-live-config.yaml
```

Useful Bipod Live command-line flags:

- `-c`, `--config <path>`: Specify the YAML config file (defaults to `bipod-live-config.yaml`)
- `--check-config`: Validate configuration and check whether the model path exists, then exit
- `--self-test`: Run built-in reliability self-tests in a temporary directory and exit
- `--version`: Print the Bipod Live version and exit

---

# OpenVINO GPU Acceleration

BIPOD can utilise OpenVINO CPU and GPU backends where supported.

Performance depends on hardware, drivers, operating system configuration, OpenVINO version, and available acceleration devices.

Typical supported hardware includes:

- Intel HD Graphics
- Intel Iris Xe
- Intel Arc
- Modern AVX2-capable Intel CPUs
- Modern AVX2-capable AMD CPUs

Intel integrated GPUs often provide substantial performance improvements compared to CPU-only inference.

> If your computer comfortably runs Windows 11 without compatibility bypasses, there is a good chance it can run BIPOD.

---

# Requirements

### Recommended

- Python 3.12+
- AVX2-capable CPU
- 8 GB RAM or more
- SSD storage

### Supported Platforms

- Windows 10
- Windows 11
- Ubuntu
- Debian-based Linux distributions
- Windows Subsystem for Linux (WSL)

---

# Disclaimer

This project is provided without warranty.

Computer vision is complicated. Video decoding is complicated. Cameras are complicated.

Some hardware, drivers, codecs, or camera streams may not behave exactly as expected.

If something breaks:

1. Open a GitHub issue.
2. Consult your favourite AI.
3. Experiment.
4. Learn something new.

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

Good luck, and happy detecting.
