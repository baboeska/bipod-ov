# AI BIPOD for Video (OpenVINO)

## Batch video processor with object event extraction.

Unlike the image sorter, this script does not copy or sort video files. Instead, it reads through your video library, samples a frame every few seconds, and generates a searchable **CSV log of object events**. 

If a person walks past a security camera, BIPOD will log exactly when they entered, when they left, and their peak confidence score.

**Performance:**
Because this script samples video frames (by default, 1 frame every 2 seconds) instead of processing every single frame, it is highly efficient.
- **AMD Ryzen 4650U (CPU):** Processes a 10-minute clip in roughly 15–30 seconds (depending on native FPS).
- **Intel Iris Xe (iGPU):** Near-instantaneous processing.

Intended usage: Parsing MotionEye, Frigate, MiBee, or generic security camera archives to find out *what* happened and *when*, without watching hours of empty footage.

No warranty. May not work for you without a little time and learning. If you build off this code, please share and share alike.

Thanks and kind regards to DeepSeek AI, ChatGPT, and Google Search AI :)

---

## How it works (The Pipeline)

1. **Video Decoding:** Uses `PyAV` (FFmpeg) to open the video. If a file is corrupted or missing a codec, it catches the exact error and logs it without crashing the batch.
2. **Frame Sampling:** Skips frames to hit your target sample rate (e.g., 1 frame every 2.0 seconds). This is the biggest performance saver.
3. **Inference:** Runs YOLO26s via OpenVINO on the sampled frames.
4. **Tracking:** Uses `ByteTrack` (from the `supervision` library) to assign a persistent ID to an object across multiple sampled frames.
5. **Event Logging:** When an object's track ends, it writes one single row to the CSV containing the total duration.

---

## Installation

If you used the provided `install-bipod-ov.sh` script, `av` is already included. 

If you are installing manually, ensure you install `av` along with your other OpenVINO dependencies:
```bash
source ~/bipod-yolo26s-ov/bin/activate
pip install --upgrade pip
pip install ultralytics openvino opencv-python tqdm supervision av trackers

(Note: If you need INT8 acceleration, additionally install pip install nncf)
Usage

Ensure your virtual environment is activated, and point the script at your folder of videos.
Basic Run (CPU)
bash

python bipod-ov-video.py -i ~/Videos -o ~/Video_Events -m ./yolo26s_openvino_model/ --sample-sec 2.0

Intel iGPU Acceleration

If you have set up the Intel OpenCL drivers (see the main image README), you can force the use of your iGPU:
bash

python bipod-ov-video.py -i ~/Videos -o ~/Video_Events -m ./yolo26s_openvino_model/ --device GPU

Understanding the Output

The script creates two files in your output directory:
1. events.csv

This is the main output. It appends to this file every time you run the script, creating a permanent database of your video archive.
Column	Description
video_file	The name of the video file.
class_name	The object detected (e.g., person, car, dog).
start_time_sec	The exact timestamp in the video where the object first appeared (e.g., 145.2 for 2:25.2).
end_time_sec	The timestamp where the object was last seen.
duration_sec	How long the object was on screen (End - Start).
peak_confidence	The highest confidence score recorded for this object.
track_id	The internal ID ByteTrack assigned to the object.
2. failures.csv

If a video is corrupted, 0 bytes, or missing a codec, the script logs the exact FFmpeg error message here (e.g., Error during frame decoding: Invalid data found when processing input) and moves on to the next file.
Advanced Flags

You can tune the script's performance and sensitivity with these flags:
Flag	Default	What it does
--sample-sec 2.0	2.0	How many seconds to skip between sampled frames. Set to 5.0 to process 60% faster, or 1.0 for maximum precision on fast-moving objects.
--conf 0.40	0.40	The confidence threshold required to log a detection.
--device cpu	cpu	Set to GPU to use Intel/AMD integrated graphics via OpenVINO.
Problems?

Video decoding is complex. If a specific camera format fails, the error will be logged in failures.csv.

If you need help, raise an issue here, or consult your favourite AI. Google Search AI, DeepSeek, and ChatGPT all contributed to this.
