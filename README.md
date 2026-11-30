# 🥛 DairyFusion AI — Yoghurt Cup Defect Detection & RAG Inspection System

An end-to-end computer vision and Retrieval-Augmented Generation (RAG) quality assurance (QA) pipeline that detects, localizes, and explains manufacturing defects in dairy yoghurt cups.

## 📋 Overview
DairyFusion AI combines **YOLOv11** object detection with a **FAISS-backed RAG pipeline** and an interactive **Streamlit** web application. Instead of outputting raw bounding boxes alone, the system retrieves domain-specific root causes, severity classifications, and corrective actions from a structured 12-class knowledge base and synthesizes human-readable QA inspection reports (`PASS`, `REVIEW`, or `REJECT`).

## 🎯 Detected Classes (12 Categories)
* **Primary Container:** `cup`
* **Physical & Biological Contamination:** `dustparticle`, `eyelash`, `hair`, `insect`, `plasticparticle`
* **Fill-Level & Process Defects:** `overfill`, `underfill`, `foam`, `residue`, `waterbubble`, `waterlayer`

## ✨ Key Features
* **Automated Data Validation & EDA:** Parses mixed YOLO polygon/bounding-box annotations, verifies image-to-label alignment across train/validation/test splits, and analyzes class imbalance and spatial defect heatmaps.
* **YOLOv11 Transfer Learning:** Fine-tuned YOLOv11 detector with bounding-box-aware data augmentation (`Albumentations`) to localize multiple defects and predict class confidence scores.
* **RAG-Based Defect Reporting:** Embeds a structured 12-class QA knowledge base using `all-MiniLM-L6-v2` into a **FAISS** vector database and uses **Qwen2.5-Instruct** to generate grounded root-cause explanations and dispositions.
* **Interactive Streamlit Dashboard:** Upload yoghurt cup images, inspect predicted bounding boxes, explore dataset distributions and model metrics (`Precision`, `Recall`, `F1-Score`, `mAP`), and export downloadable QA reports (`.md`, `.csv`, `.json`).

## 🛠️ Tech Stack
* **Computer Vision & Deep Learning:** Python, PyTorch, Ultralytics YOLOv11, OpenCV, Albumentations
* **RAG & NLP:** FAISS, Sentence-Transformers (`all-MiniLM-L6-v2`), Hugging Face Transformers (`Qwen2.5-Instruct`)
* **Frontend & Visualization:** Streamlit, Plotly, Matplotlib, Seaborn, Pandas

## 📁 Project Structure
```text
DairyFusion_AI/
├── app.py                              # Interactive Streamlit application
├── DairyFusion_AI.ipynb                # Data preprocessing, EDA, YOLOv11 training & RAG pipeline
├── best.pt                             # Trained YOLOv11 model weights
├── results.csv                         # Training & validation metrics log
├── confusion_matrix_normalized.png     # Normalized confusion matrix
├── BoxPR_curve.png                     # Precision-Recall curve
└── archive/                            # Dataset directory (train, val, test splits & data.yaml)
