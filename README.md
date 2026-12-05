# yolov8-visioneye-fire-smoke-detection
Computer vision project using YOLOv8 for VisionEye object mapping and custom fire/smoke detection on the Neural Ocean dataset.
# 🚀 YOLOv8 VisionEye Mapping & Custom Fire/Smoke Detection

An end-to-end Computer Vision suite built using **Ultralytics YOLOv8**, **OpenCV**, and **Roboflow** in Google Colab. This project integrates real-time video analytics, object counting, viewpoint-based spatial mapping (`VisionEye`), and custom object detection trained on fire and smoke images.

---

## 📌 Project Overview & Subtasks

### 1️⃣ Traffic & Video Object Counting (`Subtask 2`)
- **Objective:** Track and count vehicles and objects moving across designated region lines in real-time video feeds.
- **Tech Stack & Pipeline:** Utilizes YOLOv8 tracking modules paired with OpenCV drawing tools to log directional crossings and generate annotated video outputs (`counted_output.mp4`).

### 2️⃣ VisionEye Spatial Mapping (`Subtask 3`)
- **Objective:** Map target class detections (`person`, `car`, `motorcycle`, `bicycle`) relative to a fixed visual reference anchor (`vision_point`).
- **Tech Stack & Pipeline:** Computes real-time pixel distances and visual vectors from object centroids to the reference point, rendering mapped trajectory streams (`visioneye_output.mp4`).

### 3️⃣ Custom Fire & Smoke Detection (`Subtask 4`)
- **Objective:** Train a specialized detection model to identify `fire` and `smoke` hazards in real-world scenarios using the **Neural Ocean** dataset (`v3`).
- **Training Strategy:**
  - **Base Model:** `yolov8s.pt`
  - **Image Resolution:** 640x640
  - **Optimizer:** `SGD` (Learning rate: `0.01`)
  - **Early Stopping:** Configured with `patience=4`, stopping cleanly at **Epoch 5** with `mAP50 ≈ 0.492`.
  - **Weights Exported:** Checkpoints saved as `best.pt` (optimal validation metric) and `last.pt` (final epoch).
- **Inference & Generalization:** Tested `best.pt` with confidence threshold `conf=0.25` on unseen test images, successfully isolating active fire zones while maintaining zero false positives on non-fire control samples.

---

## 🛠️ Tech Stack & Dependencies

- **Framework:** Ultralytics YOLOv8
- **Core Language:** Python 3.x
- **Computer Vision:** OpenCV (`cv2`), Pillow (`PIL`)
- **Dataset Management:** Roboflow API
- **Environment:** Google Colab GPU Accelerated Runtime

---

## 📂 Repository Structure

```text
.
├── Yolo_assignment.ipynb                   # Complete execution notebook covering all 4 subtasks
├── README.md                               # Project documentation & summary
