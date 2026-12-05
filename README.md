# yolov8-visioneye-fire-smoke-detection
Computer vision project using YOLOv8 for VisionEye object mapping and custom fire/smoke detection on the Neural Ocean dataset.
# 🚀 YOLOv8 VisionEye Mapping & Custom Fire/Smoke Detection

An end-to-end Computer Vision suite built using **Ultralytics YOLOv8**, **OpenCV**, and **Roboflow** in Google Colab. The project covers the full assignment pipeline across four subtasks—from initial setup and detection workflow to traffic counting, spatial mapping (`VisionEye`), and custom fire/smoke detection.

---

## 📌 Project Overview & Subtasks

### 1️⃣ Initial Setup & Baseline YOLOv8 Workflow (`Subtask 1`)
- **Objective:** Prepare the Google Colab environment, configure Ultralytics YOLOv8 dependencies, and establish the foundational object detection workflow used across the assignment.
- **Pipeline:** Environment setup, library imports, and baseline YOLOv8 inference setup inside `Yolo_assignment.ipynb`.

### 2️⃣ Traffic & Video Object Counting (`Subtask 2`)
- **Objective:** Track and count objects moving across designated lines in video feeds.
- **Pipeline:** Uses YOLOv8 tracking and OpenCV annotations to log counts across frames and export the processed video (`counted_output.mp4`).

### 3️⃣ VisionEye Spatial Mapping (`Subtask 3`)
- **Objective:** Map detected target classes (`person`, `car`, `motorcycle`, `bicycle`) relative to a visual reference anchor (`vision_point`).
- **Pipeline:** Evaluates spatial relationships relative to the reference point and generates the mapped output video (`visioneye_output.mp4`).

### 4️⃣ Custom Fire & Smoke Detection (`Subtask 4`)
- **Objective:** Train and evaluate a custom YOLOv8 model for detecting `fire` and `smoke` hazards on the **Neural Ocean** dataset (`v3`).
- **Training Configuration & Results:**
  - **Base Model:** `yolov8s.pt`
  - **Image Size:** `640`
  - **Optimizer & Learning Rate:** `SGD` (`lr0=0.01`)
  - **Early Stopping:** `patience=4` (stopped cleanly at **Epoch 5** with `mAP50 ≈ 0.492`)
  - **Saved Weights:** `best.pt` and `last.pt` under `/content/runs/detect/neural_ocean_exp-2/weights/`
- **Inference & Testing:** Verified `best.pt` (`conf=0.25`) on unseen images, accurately highlighting fire regions while avoiding false detections on unrelated/non-fire images.

---

## 🛠️ Tech Stack

- **Python**
- **Ultralytics YOLOv8** (`ultralytics`)
- **OpenCV** (`cv2`) & **Pillow** (`PIL`)
- **Roboflow** (`roboflow`)
- **Google Colab**

---

## 📂 Repository Contents

```text
.
├── Yolo_assignment.ipynb                   # Complete Google Colab notebook for all 4 subtasks
└── README.md                               # Project documentation and overview
