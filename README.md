# Smart Crosswalk Monitor

**Live demo:** https://knarf24.github.io/smart-crosswalk-monitor/

Upload traffic footage, mark the crosswalk, and get a report of every vehicle that did not stop for a pedestrian, with a snapshot and a zoomed crop of each one. It runs entirely in the browser: no install, no server, and no video leaves your device.

![Smart Crosswalk Monitor flagging a car that did not yield](docs/preview.jpg)

## The problem
Pedestrians are hit at busy crossings, and nobody has data on how often drivers fail to stop. Councils, schools and residents' groups can use a phone video or an existing camera clip to measure it and back up a request for a speed bump, a signal or a crossing guard.

## Features
- **Pedestrian and vehicle detection** in every frame (MediaPipe Object Detector, EfficientDet COCO models, GPU with CPU fallback).
- **Tracking** so each person and vehicle is counted once.
- **Draw your own crosswalk** on any video by clicking its corners.
- **Background subtraction** (running average) to tell moving vehicles from parked ones, with a "Motion view" overlay.
- **Rules:** a moving vehicle that enters the crosswalk while a pedestrian is already on it **did not yield**; one that waits near the crossing first **yielded**; one that crosses when it is empty **passed clear**.
- **Evidence log** with the frame and a vehicle close-up for each event, plus **number plate reading** (Tesseract OCR) you can correct by hand.
- **Yield rate**, pedestrian and vehicle counts, and a **CSV report** download.
- Works with uploaded videos, a **live camera**, and a built-in sample clip. "Overhead camera" mode handles drone footage, where the detector often mislabels cars seen from above.

## Tools used

JavaScript, MediaPipe Object Detector with EfficientDet models, and Tesseract OCR for number plates.

## How it fits together

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture/architecture-dark.svg">
  <img src="docs/architecture/architecture-light.svg" alt="Architecture diagram of Smart Crosswalk Monitor: video frames go to the bundled MediaPipe object detector and to background subtraction; app.js tracks people and vehicles, applies the yield rules inside the drawn crosswalk, logs evidence with an optional Tesseract.js plate reading, and exports a CSV report, all in the browser." width="640">
</picture>

Each video frame goes through MediaPipe's object detector and a background-subtraction check. `app.js` tracks every person and vehicle, applies the yield rules inside the crosswalk you drew, and logs evidence for each event. Everything runs in the browser, so no video leaves the device.
Every box is linked to the code it describes in the [interactive version](https://frank-ncube-portfolio.vercel.app/architecture/smart-crosswalk-monitor.html).
The diagram was made with [Archify](https://github.com/tt-a1i/archify) from `docs/architecture/architecture.archify.json`, checked against commit `1529f24`.

## Tips for your own footage
- A fixed camera works best. Draw the crosswalk to cover the painted stripes.
- Plates are only readable when the car is close and the video is sharp; you can always type the plate in.
- "Accurate model" finds more objects but is slower on phones.

## Run locally
```
python3 -m http.server 8000
```
Then open http://localhost:8000. Add `?cpu` to the URL to force CPU detection.

## Files
- `index.html`, `styles.css`, `app.js`: the app.
- `rules.mjs`: the yield rules and crosswalk geometry, kept free of the page so they can be tested.
- `tests/rules.test.mjs`: tests for the rules with made-up tracks (`node --test tests/*.test.mjs`).
- `vendor/mediapipe/`: MediaPipe Tasks Vision 0.10.21 (Apache-2.0).
- `models/`: EfficientDet-Lite0 and Lite2 object detectors from MediaPipe (Apache-2.0).
- `vendor/tesseract/`: Tesseract.js 7 with the English LSTM model (Apache-2.0).
- `media/`: sample clip, see [media/ATTRIBUTION.md](media/ATTRIBUTION.md) (CC BY 4.0, Intel).

## Disclaimer
A demonstration and data-gathering tool. Detections can be wrong; do not use its output on its own to accuse or fine anyone.
