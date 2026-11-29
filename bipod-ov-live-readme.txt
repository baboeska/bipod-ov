# Bipod Live (Bipod-OV)

**Bipod Live** is a lightweight, event-triggered camera recorder built on **YOLO**, **OpenVINO**, and **ByteTrack**.

Instead of continuously recording video, Bipod Live watches one or more camera streams, detects objects of interest, tracks their movement, and records video only while activity is occurring. A configurable pre-buffer ensures recording includes several seconds before the trigger event.

Designed for hobbyists, home surveillance, wildlife monitoring, workshops, farms, and small sites, Bipod Live prioritizes simplicity and portability over enterprise NVR complexity.

---

## Features

- Multi-camera support
- YOLO object detection
- OpenVINO acceleration support
- ByteTrack object tracking
- Event-based recording
- Configurable pre-event video buffering
- Automatic event logging to CSV
- Stationary object filtering
- Automatic stream reconnection
- Linux and Windows compatible
- Single YAML configuration file

---

## How It Works

Each camera runs in its own worker thread.

1. Frames are continuously read from the camera stream.
2. Recent frames are stored in a rolling memory buffer.
3. YOLO performs object detection at a configurable interval.
4. ByteTrack assigns temporary track IDs.
5. Objects that remain stationary beyond a configured dwell time are ignored.
6. When active moving objects are detected:
   - Recording begins.
   - Buffered frames are written first.
   - Live frames continue recording.
7. Recording continues until:
   - Activity stops and timeout expires,
   - Maximum event duration is reached,
   - Stream disconnects,
   - Shutdown occurs.

---

## Supported Detection Classes

Any class supported by your YOLO model may be used.

Example:

```yaml
classes:
  - person
  - car
  - bus
  - truck
  - motorcycle
  - bicycle
  - dog
  - cat
```

The `--list-classes` option can be used to display all classes available in your model.

```bash
python bipod-live.py --list-classes
```

---

## Installation

### Linux / Windows

Install required packages:

```bash
python -m pip install ultralytics "ultralytics[export-openvino]" openvino supervision trackers PyYAML
```

---

## Configuration

Example configuration:

```yaml
cameras:
  - name: driveway1
    url: "http://192.168.2.10:81/stream"

  - name: driveway2
    url: "http://192.168.2.20:81/stream"

detection:
  model: "./yolo26s_openvino_model"
  interval: 1.0
  confidence: 0.40
  classes:
    - person
    - car
    - bus
    - truck
    - motorcycle
    - bicycle
    - dog
    - cat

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
```

---

## Running Bipod Live

Start normally:

```bash
python bipod-live.py -c config.yaml
```

Override configuration options:

```bash
python bipod-live.py \
  -c config.yaml \
  --model ./yolo26s_openvino_model \
  --output ./recordings \
  --interval 1 \
  --conf 0.4
```

---

## Output Structure

Recordings are organized by camera and date:

```text
recordings/
├── events.csv
├── driveway1/
│   └── 2026-11-29/
│       ├── event_20261129_081500.mp4
│       └── event_20261129_093225.mp4
└── driveway2/
    └── 2026-11-29/
        └── event_20261129_183445.mp4
```

---

## Event Log

Every completed recording is written to:

```text
recordings/events.csv
```

Fields:

| Field | Description |
|---------|---------|
| end_time | Event completion time |
| camera | Camera name |
| video_path | Recording path |
| reason | Why recording ended |
| classes | Objects detected |
| track_ids | Track IDs observed |
| frames_written | Total frames recorded |
| event_elapsed_seconds | Event duration |

---

## Stationary Object Filtering

A common problem in surveillance systems is repeatedly triggering on parked vehicles or objects left in view.

Bipod Live attempts to reduce this by tracking object motion over time.

Objects that remain stationary longer than:

```yaml
max_stationary_seconds: 30
```

are excluded from active event triggering until movement resumes.

The movement threshold is controlled by:

```yaml
min_move_ratio: 0.02
```

which represents movement relative to overall image size.

---

## Notes

This is currently a **v1 prototype implementation**.

Design choices prioritize portability and simplicity:

- Streams are decoded and re-encoded using OpenCV.
- Compressed RTSP packet copying is not currently implemented.
- Detection runs in the capture thread.
- High inference latency may reduce effective frame sampling rate.
- Track IDs represent temporary tracking identifiers only.
- This is not a facial recognition system.

---

## Suitable Uses

- Home security
- Rural property monitoring
- Driveway monitoring
- Wildlife observation
- Workshop monitoring
- Construction sites
- Small business surveillance

---

## Privacy and Legal Notice

Only monitor cameras and locations that you own or are authorized to observe.

Users are responsible for complying with all local laws, privacy regulations, and surveillance requirements within their jurisdiction.

---

## Bipod-OV Project

Bipod Live is part of the **Bipod-OV** family of OpenVINO-powered computer vision tools:

https://github.com/baboeska/bipod-ov

The goal of the project is to provide practical, lightweight AI vision utilities that can run on ordinary hardware, ranging from older CPUs through to modern Intel integrated GPUs and OpenVINO-accelerated systems.
