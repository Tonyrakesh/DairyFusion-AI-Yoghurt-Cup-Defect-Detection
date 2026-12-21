# 🥛 DairyFusion AI — Yoghurt Cup Defect Detection & RAG Inspection System

An end-to-end computer vision and Retrieval-Augmented Generation (RAG) quality assurance (QA) pipeline that detects, localizes, and explains manufacturing defects in dairy yoghurt cups.

## 📋 Overview
DairyFusion AI integrates **YOLOv11** object detection with a **FAISS-backed RAG pipeline** and an interactive **Streamlit** web application. Instead of outputting raw bounding boxes alone, the system retrieves domain-specific root causes, severity classifications, and corrective actions from a structured 12-class knowledge base and synthesizes human-readable QA inspection reports (`PASS`, `REVIEW`, or `REJECT`).

## 🎯 Detected Classes (12 Categories)
* **Primary Container:** `cup`
* **Physical & Biological Contamination:** `dustparticle`, `eyelash`, `hair`, `insect`, `plasticparticle`
* **Fill-Level & Process Defects:** `overfill`, `underfill`, `foam`, `residue`, `waterbubble`, `waterlayer`

## ✨ Key Features
* **Automated Data Validation & EDA (`DairyFusionAI.ipynb`):** Parses mixed YOLO polygon and bounding-box annotations, verifies image-to-label alignment across train/validation/test splits, and analyzes class distribution, bounding box geometry, and spatial defect heatmaps.
* **YOLOv11 Transfer Learning:** Fine-tuned YOLOv11 detector with bounding-box-aware data augmentation (`Albumentations`) to localize multiple defects and predict class confidence scores.
* **RAG-Based Defect Reporting:** Uses exact class matches for known detector outputs and a **FAISS** semantic fallback for other classes, then uses **Qwen2.5-0.5B-Instruct** (with an instant rule-grounded fallback mode) to generate root-cause explanations and dispositions. PASS/REVIEW/REJECT is derived directly from detected classes and the knowledge base.
* **Interactive Streamlit Dashboard (`app.py`):** Upload yoghurt cup images, inspect predicted bounding boxes and confidence scores, browse the 12-class knowledge base, explore dataset distributions and model metrics (`Precision`, `Recall`, `F1-Score`, `mAP@50`), and download QA inspection reports (`.md`).

## 🛠️ Tech Stack
* **Computer Vision & Deep Learning:** Python, PyTorch, Ultralytics YOLOv11, OpenCV, Albumentations
* **RAG & NLP:** FAISS, Sentence-Transformers (`all-MiniLM-L6-v2`), Hugging Face Transformers (`Qwen/Qwen2.5-0.5B-Instruct`)
* **Frontend & Visualization:** Streamlit, Plotly, Matplotlib, Seaborn, Pandas

## 📁 Repository Structure
```text
DairyFusion-AI-Yoghurt-Cup-Defect-Detection/
├── app.py                              # Interactive Streamlit inspection & RAG web application
├── DairyFusionAI.ipynb                 # End-to-end data preprocessing, EDA, YOLOv11 training & RAG notebook
├── best.pt                             # Trained YOLOv11 model weights (tracked via Git LFS)
├── results.csv                         # YOLOv11 training & validation metrics log
├── BoxPR_curve.png                     # Precision-Recall (PR) curve
├── confusion_matrix_normalized.png     # Normalized confusion matrix
├── .gitattributes                      # Git LFS tracking configuration for *.pt weights
└── .gitignore                          # Excludes virtual environments and raw dataset folders
```

## 🚀 Quick Start (Local Setup)

1. **Clone the repository (with Git LFS for model weights):**
   ```bash
   git lfs install
   git clone https://github.com/Tonyrakesh/DairyFusion-AI-Yoghurt-Cup-Defect-Detection.git
   cd DairyFusion-AI-Yoghurt-Cup-Defect-Detection
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install ultralytics streamlit plotly opencv-python pillow pandas
   pip install faiss-cpu sentence-transformers transformers accelerate
   ```

4. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser, upload a yoghurt cup image, and generate an automated QA inspection report.