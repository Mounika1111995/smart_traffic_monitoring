# 🚦 AI-Based Intelligent Traffic Monitoring & Vehicle Analytics System

An end-to-end computer vision and deep learning traffic intelligence platform engineered to perform real-time multi-class vehicle detection, multi-object tracking (ByteTrack / DeepSORT), virtual tripwire line counting, perspective-calibrated vehicle speed estimation, automated number plate recognition (ANPR), interactive analytics dashboards, and grounded Generative AI traffic reporting.

---

## 📸 Dashboard Overview & Reference UI

The application features a sleek dark-themed real-time dashboard built with Streamlit and Plotly, matching the reference interface:

- **LIVE Video Stream**: Annotations for bounding boxes, vehicle classifications, calibrated velocity tags (`Car - 42 km/h`, `Bus - 30 km/h`), license plate tags, and speeding violation alerts in red.
- **Real-Time KPI Cards**: Current Vehicle Count, Average Velocity (km/h), Estimated Congestion Level (Free Flow / Moderate / Heavy), Speed Violations, and OCR Plates.
- **Interactive Plotly Visualizations**:
  - **Traffic Volume (Past 24 Hours)**: Hourly throughput trend line with interactive hover details.
  - **Vehicle Velocity & Distribution**: Bar chart comparing counts and velocities across Cars, Buses, Motorcycles, Delivery Vans, Trucks, and Auto-rickshaws.
- **Generative AI Traffic Assistant**: Strictly grounded on SQL records to explain vehicle statistics, identify peak traffic hours, and compile downloadable PDF reports.

---

## 🏛️ System Architecture & Modules

```
CNN_Project/
├── app.py                         # Interactive Streamlit Traffic Analytics Dashboard
├── evaluate_models.py             # Model evaluation benchmarks (mAP, MOTA, MAE, OCR)
├── run_tests.py                   # Automated test runner for all modules
├── requirements.txt               # Pinned project dependencies
├── config/
│   ├── __init__.py
│   └── settings.py                # Calibration defaults, speed limits, and directories
├── core/
│   ├── video_recorder.py          # Module A: Video stream capture, record, pause, stop & save
│   ├── detector.py                # Module B: Multi-class vehicle detection & subclassification
│   ├── tracker.py                 # Module C: ByteTrack / DeepSORT tracking & direction logic
│   ├── plate_recognizer.py        # Module D: Plate localization, preprocessing & OCR
│   ├── counter.py                 # Module E: Virtual tripwire line crossing & flow breakdown
│   ├── speed_estimator.py         # Module F: Perspective Homography metric speed estimation
│   └── genai_assistant.py         # Module I: Grounded GenAI analytical assistant
├── database/
│   ├── models.py                  # Dataclass entity schemas
│   └── db_manager.py              # Module G: SQLite storage & MySQL export/migration
├── reports/
│   └── pdf_generator.py           # Module I: Publication-grade ReportLab PDF generator
├── utils/
│   ├── sample_data_generator.py   # Module J: Synthetic traffic video & database seed generator
│   ├── visualizer.py              # Visual overlays (bounding boxes, speed tags, HUD, zones)
│   └── model_evaluator.py         # Precision, Recall, MOTA, MAE, and OCR metric calculator
├── tests/                         # Full automated test suite (12 tests)
└── data/
    ├── sample_videos/             # Sample & uploaded traffic footage
    ├── captures/                  # Cropped vehicle & license plate snapshots
    ├── records/                   # Recorded session footage
    └── exports/                   # Exported PDF reports, MySQL scripts, and JSON benchmarks
```

---

## 📦 Functional Modules (A through J)

### A. Traffic Video Recording
- Supports **live webcams (0)**, **CCTV RTSP/HTTP streams**, **uploaded videos (MP4/AVI/MOV)**, and built-in **sample traffic intersection video**.
- Full recording lifecycle controls: **Start Recording**, **Pause**, **Resume**, **Stop & Save**.
- Concurrently writes original raw video and annotated video feeds to `data/records/`.

### B. Vehicle Detection and Classification
- Detects and categorizes 7 target vehicle types:
  1. **Cars**
  2. **Motorcycles**
  3. **Buses**
  4. **Trucks**
  5. **Auto-rickshaws** (identified via enclosed cabin aspect ratio heuristics)
  6. **Vans** (identified via height-to-width boxiness signatures)
  7. **Bicycles**
- Backed by YOLOv8 deep learning network with seamless fallback to OpenCV computer vision filters.

### C. Vehicle Tracking (ByteTrack / DeepSORT)
- Assigns unique, persistent tracking IDs (`track_id`) across consecutive video frames.
- Maintains spatial centroid trajectories to calculate motion displacement vectors $(\Delta x, \Delta y)$.
- Determines vehicle movement direction:
  - **INCOMING**: Moving downward toward the camera view.
  - **OUTGOING**: Moving upward away from the camera view.
- Prevents redundant ID switching and duplicate counts.

### D. Number Plate Detection and Recognition (ANPR)
- Localizes vehicle registration plates in the lower bumper region using morphological gradients and Sobel filtering.
- Preprocesses cropped plate images using bilateral denoising, CLAHE contrast enhancement, and Laplacian blur detection.
- Handles low-contrast or blurred plates gracefully with an `"UNCLEAR"` status flag and confidence rating.
- Automatically archives vehicle snapshots and plate cutouts to `data/captures/`.

### E. Vehicle Counting
- Implements virtual tripwire line-crossing intersection algorithms.
- Counts vehicles precisely as their centroid crosses the configurable counting line.
- Aggregates counts across total vehicles, individual categories, and directional flow (incoming vs. outgoing).
- Uses a hash set of verified vehicle IDs to prevent duplicate counts.

### F. Calibrated Vehicle Speed Estimation
#### Theoretical Grounding & Perspective Correction
Directly converting pixel displacement to real-world velocity is scientifically invalid due to **perspective foreshortening** (a distant vehicle moving 50 km/h displaces only ~2 pixels/frame, whereas an identical vehicle up close displaces ~35 pixels/frame).

To ensure real-world metric validity:
1. Four reference points on the road surface define a quadrilateral calibration zone.
2. A $3 \times 3$ **Planar Homography Matrix** $H$ maps the image coordinates to a rectified metric rectangle:
   $$\begin{bmatrix} X' \\ Y' \\ Z' \end{bmatrix} = H \begin{bmatrix} x_{\text{image}} \\ y_{\text{image}} \\ 1 \end{bmatrix}, \quad X_{\text{meters}} = \frac{X'}{Z'}, \; Y_{\text{meters}} = \frac{Y'}{Z'}$$
3. Ground-contact points (bottom-center of each vehicle bounding box) are projected into real-world meters $(X, Y)$.
4. Velocity is computed from metric displacement over time:
   $$v = \left(\frac{\sqrt{\Delta X^2 + \Delta Y^2}}{\Delta t}\right) \times 3.6 \quad [\text{km/h}]$$
5. Applies Exponential Moving Average (EMA) smoothing to filter out single-frame bounding box vibrations.
6. Flags speeding vehicles exceeding the user-configured speed limit in bright red with real-time HUD alerts.

#### Limitations & Calibration Assumptions
- **Planar Surface Assumption**: The road within the calibration zone must be flat (no steep crests or dips).
- **Camera Rigidity**: Camera tilt, pan, or vibration alters the projective plane and requires recalibration.
- **Zone Boundaries**: Vehicle speeds computed outside the 4 calibration reference points are uncalibrated and disregarded.

### G. Database Management (SQLite & MySQL)
- Stores full audit logs: `vehicle_id`, `category`, `plate_number`, `plate_confidence`, `timestamp`, `speed_kmh`, `direction`, `vehicle_image_path`, `plate_image_path`, `video_source`, and `is_violation`.
- Native SQLite database: `data/traffic_monitoring.db`.
- **MySQL Migration Utility**: Generates a standard MySQL schema and import script (`data/mysql_migration.sql`) to transition to cloud MySQL/MariaDB instances.

### H. Traffic Analytics Dashboard
- Interactive Plotly charts:
  - 24-hour traffic volume curve.
  - Category breakdown and velocity bars.
- Real-time KPI indicators matching the reference dashboard UI.
- Filterable tables for recent detections and speeding violations.

### I. Generative AI Traffic Assistant
- Grounded intelligence assistant providing natural-language traffic summaries.
- Analyzes hourly data to pinpoint peak rush hours and secondary congestion peaks.
- Answers user queries regarding fleet distribution, violation statistics, and camera metrics without hallucinating data.
- Compiles publication-ready **PDF Reports** with KPI tables, violation registries, and calibration disclaimers using ReportLab.

### J. Model Evaluation & Benchmarks
- Benchmark script (`evaluate_models.py`) measuring:
  - Multi-class Precision, Recall, and mAP@50.
  - Tracking MOTA and ID switches.
  - Speed Estimation MAE and RMSE in km/h.
  - License plate OCR match rate.

---

## 🚀 Quickstart & Usage

### 1. Installation
Clone repository and install requirements:
```bash
cd c:\Users\vvsiv\OneDrive\Desktop\projects\CNN_Project
pip install -r requirements.txt
```

### 2. Launching the Interactive Dashboard
Run the Streamlit application:
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

### 3. Running Automated Tests
Run the comprehensive 12-test automated test suite:
```bash
python run_tests.py
```

### 4. Running Model Evaluation Benchmarks
Generate full benchmark metrics and JSON evaluation report:
```bash
python evaluate_models.py
```

---

## 📄 License
MIT License. Open-source and ready for production deployment.

