import os
import json
import cv2
import faiss
import torch
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from datetime import datetime
from PIL import Image
from ultralytics import YOLO
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

# -------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & CLEAN UI STYLING
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="DairyFusion AI | Quality Inspection & RAG System",
    page_icon="🥛",
    layout="wide"
)

st.markdown("""
<style>
    .verdict-pass { background-color: #1b4332; color: #d8f3dc; padding: 12px 16px; border-radius: 6px; font-weight: 600; border-left: 5px solid #2d6a4f; }
    .verdict-review { background-color: #5c4716; color: #fff3b0; padding: 12px 16px; border-radius: 6px; font-weight: 600; border-left: 5px solid #e09f3e; }
    .verdict-reject { background-color: #590d22; color: #ffccd5; padding: 12px 16px; border-radius: 6px; font-weight: 600; border-left: 5px solid #c9184a; }
</style>
""", unsafe_allow_html=True)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------------------------------------------------------
# 2. STRUCTURED DEFECT KNOWLEDGE BASE (12 CLASSES)
# -------------------------------------------------------------------------
DEFECT_KNOWLEDGE_BASE = [
    {
        "class_id": 0, "class_name": "cup",
        "category": "Primary Container / Reference Object", "severity": "None",
        "description": "Primary dairy yoghurt container serving as the spatial region of interest (ROI).",
        "root_cause": "Standard production packaging unit.",
        "corrective_action": "Approve unit if no defect anomalies are detected within the container."
    },
    {
        "class_id": 1, "class_name": "dustparticle",
        "category": "Physical Foreign Matter Contamination", "severity": "High",
        "description": "Airborne particulate specks, powder residue, or environmental debris on the yoghurt surface or rim.",
        "root_cause": "Inadequate HEPA filtration in the filling zone or static attraction on plastic cups.",
        "corrective_action": "Reject cup; inspect laminar airflow hoods and clean filling nozzles."
    },
    {
        "class_id": 2, "class_name": "eyelash",
        "category": "Biological Foreign Matter Contamination", "severity": "Critical",
        "description": "Short, curved human eyelash strand deposited on the yoghurt surface or container edge.",
        "root_cause": "Breach in operator PPE compliance near open filling lines.",
        "corrective_action": "Quarantine batch; enforce facial barrier protocols and sanitize line."
    },
    {
        "class_id": 3, "class_name": "foam",
        "category": "Process / Aeration Defect", "severity": "Low",
        "description": "Clusters of frothy air pockets or dense white foam on top of the yoghurt fill.",
        "root_cause": "Excessive agitation during pumping or high filling nozzle velocity.",
        "corrective_action": "Adjust filler back-pressure and nozzle immersion depth."
    },
    {
        "class_id": 4, "class_name": "hair",
        "category": "Biological Foreign Matter Contamination", "severity": "Critical",
        "description": "Elongated human or synthetic fiber strand embedded in or lying across the yoghurt.",
        "root_cause": "Improper hairnet/beard-net coverage by line personnel.",
        "corrective_action": "Immediate unit rejection and batch hold; audit gowning room compliance."
    },
    {
        "class_id": 5, "class_name": "insect",
        "category": "Biological / Pest Contamination", "severity": "Critical",
        "description": "Whole or fragmented flying or crawling insect inside the cup or on the yoghurt surface.",
        "root_cause": "Facility pest control breach or compromised air curtains.",
        "corrective_action": "Halt production line immediately; quarantine lot and trigger sanitation protocol."
    },
    {
        "class_id": 6, "class_name": "overfill",
        "category": "Fill-Level / Volume Defect", "severity": "Moderate",
        "description": "Yoghurt volume exceeds maximum fill line, reaching or spilling onto the sealing rim.",
        "root_cause": "Volumetric piston miscalibration or valve timing drift.",
        "corrective_action": "Reject cup (prevents proper foil heat-sealing) and recalibrate filler."
    },
    {
        "class_id": 7, "class_name": "plasticparticle",
        "category": "Physical Foreign Matter Contamination", "severity": "Critical",
        "description": "Shaved plastic fragments, burrs, or polymeric debris from cup molding or mechanical wear.",
        "root_cause": "De-nesting friction or defective thermoformed cup batches.",
        "corrective_action": "Reject unit; inspect de-nester blades and check incoming cup lot."
    },
    {
        "class_id": 8, "class_name": "residue",
        "category": "Surface / Sealing Hygiene Defect", "severity": "Moderate",
        "description": "Smears, dried splashes, or product drips along the cup rim or exterior wall.",
        "root_cause": "Dripping shut-off nozzles or conveyor vibration prior to lidding.",
        "corrective_action": "Reject cup to prevent seal failure; clean filler nozzle tips."
    },
    {
        "class_id": 9, "class_name": "underfill",
        "category": "Fill-Level / Net-Weight Defect", "severity": "Moderate",
        "description": "Yoghurt surface level sits noticeably below the target fill line.",
        "root_cause": "Clogged filler nozzle, air pockets in feed pipe, or low hopper level.",
        "corrective_action": "Reject cup for net-weight non-compliance; purge air from feed line."
    },
    {
        "class_id": 10, "class_name": "waterbubble",
        "category": "Surface / Texture Anomaly", "severity": "Low",
        "description": "Translucent or glossy trapped liquid/air blisters on the yoghurt surface.",
        "root_cause": "Condensation dripping from overhead equipment or localized whey separation.",
        "corrective_action": "Monitor cold-chain humidity and overhead condensation shields."
    },
    {
        "class_id": 11, "class_name": "waterlayer",
        "category": "Product Separation / Syneresis Defect", "severity": "High",
        "description": "Visible pooling of clear or yellowish liquid whey across the top surface (syneresis).",
        "root_cause": "Thermal shock, improper fermentation pH, or stabilizer imbalance.",
        "corrective_action": "Reject cup; verify incubation temperature logs and stabilizer formulation."
    }
]

CLASS_NAMES = {item["class_id"]: item["class_name"] for item in DEFECT_KNOWLEDGE_BASE}

# -------------------------------------------------------------------------
# 3. CACHED MODELS & FAISS VECTOR STORE
# -------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLOv11 Defect Detector...")
def load_yolo_model(weights_path):
    if os.path.exists(weights_path):
        return YOLO(weights_path)
    return YOLO("yolo11s.pt")

@st.cache_resource(show_spinner="Indexing Defect Knowledge Base in FAISS...")
def init_vector_store():
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    documents = [
        f"Defect Class: {item['class_name']} | Category: {item['category']} | "
        f"Severity: {item['severity']} | Description: {item['description']} | "
        f"Root Cause: {item['root_cause']} | Corrective Action: {item['corrective_action']}"
        for item in DEFECT_KNOWLEDGE_BASE
    ]
    embeddings = embedder.encode(documents, normalize_embeddings=True).astype(np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return embedder, index

@st.cache_resource(show_spinner="Loading Fast Local LLM (Qwen2.5-0.5B)...")
def load_llm():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        device_map="auto" if use_cuda else None
    )
    if not use_cuda:
        model = model.to("cpu")
    return tokenizer, model

# -------------------------------------------------------------------------
# 4. RAG PIPELINE: SEMANTIC RETRIEVAL & LLM SUMMARY GENERATION
# -------------------------------------------------------------------------
def retrieve_relevant_defects(detections, embedder, index, top_k=1):
    """Queries the FAISS vector index using detected defect classes and metadata."""
    if not detections:
        return []

    retrieved_records = []
    seen_ids = set()

    for det in detections:
        query = (
            f"Quality inspection defect '{det['Class']}' found in {det['Location']} zone. "
            f"Retrieve category, severity level, root cause, and corrective action."
        )
        query_vec = embedder.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = index.search(query_vec, top_k)

        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx not in seen_ids:
                seen_ids.add(idx)
                record = DEFECT_KNOWLEDGE_BASE[idx].copy()
                record["similarity_score"] = round(float(score), 4)
                retrieved_records.append(record)

    return retrieved_records

def generate_defect_summary(image_name, detections, retrieved_context, use_llm=False):
    """Generates a natural-language QA inspection report via LLM grounded in FAISS context."""
    defects = [d for d in detections if d["Class"] != "cup"]
    severities = [c["severity"] for c in retrieved_context if c["class_name"] != "cup"]

    if not defects:
        verdict = "PASS"
    elif any(s in ["Critical", "High"] for s in severities):
        verdict = "REJECT"
    else:
        verdict = "REVIEW"

    # Instant structured FAISS summary when LLM toggle is turned off (< 0.1s on CPU)
    if not use_llm:
        if not defects:
            return verdict, (
                f"**Inspection Verdict:** `PASS`\n\n"
                f"The yoghurt cup in `{image_name}` passed visual inspection with no defects detected above threshold."
            )
        lines = [f"**Inspection Verdict:** `{verdict}`\n", "#### Detected Defects:"]
        for d in defects:
            lines.append(f"- **{d['Class']}** ({d['Confidence (%)']}% confidence) in `{d['Location']}` zone.")
        lines.append("\n#### Retrieved QA Guidance:")
        for c in retrieved_context:
            if c["class_name"] != "cup":
                lines.append(
                    f"- **{c['class_name'].upper()}** (*{c['severity']} Severity* — {c['category']}): "
                    f"{c['description']} **Likely Cause:** {c['root_cause']} **Action:** {c['corrective_action']}"
                )
        return verdict, "\n".join(lines)

    # Full Local LLM Synthesis (Qwen2.5-0.5B-Instruct)
    tokenizer, llm_model = load_llm()

    det_summary = "\n".join([
        f"- {d['Class']} (Confidence: {d['Confidence (%)']}%, Zone: {d['Location']}, Area: {d['Area (%)']}%)"
        for d in detections
    ]) or "No objects detected."

    kb_summary = "\n".join([
        f"- {c['class_name'].upper()} | Category: {c['category']} | Severity: {c['severity']} | "
        f"Description: {c['description']} | Root Cause: {c['root_cause']} | Action: {c['corrective_action']}"
        for c in retrieved_context
    ]) or "No matching defect records."

    messages = [
        {
            "role": "system",
            "content": (
                "You are a Dairy Manufacturing Quality Assurance (QA) Inspector AI. "
                "Using ONLY the YOLOv11 detections and the retrieved defect knowledge base context provided, "
                "write a concise, professional natural-language inspection report with three sections:\n"
                "1. **Quality Verdict** (PASS, REVIEW, or REJECT)\n"
                "2. **Defect Findings & Localization** (what was detected, confidence, and spatial location)\n"
                "3. **Root Cause & Corrective Action** (strictly grounded in the retrieved context)."
            )
        },
        {
            "role": "user",
            "content": f"Image: {image_name}\n\nYOLOv11 Detections:\n{det_summary}\n\nRetrieved Knowledge Base Context:\n{kb_summary}"
        }
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt").to(llm_model.device)

    with torch.no_grad():
        output_ids = llm_model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    return verdict, generated_text

# -------------------------------------------------------------------------
# 5. SIDEBAR CONTROLS & MODEL INITIALIZATION
# -------------------------------------------------------------------------
st.sidebar.title("⚙️ Inspection Settings")
weights_path = st.sidebar.text_input("Model Weights (.pt)", value=os.path.join(APP_DIR, "best.pt"))
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)
use_llm = st.sidebar.checkbox(
    "Generate Summary with LLM",
    value=False,
    help="Unchecked = instant FAISS summary (<0.1s). Checked = Qwen2.5-0.5B LLM generation (~5-10s on CPU)."
)

yolo_model = load_yolo_model(weights_path)
embedder, faiss_index = init_vector_store()

# -------------------------------------------------------------------------
# 6. MAIN APPLICATION INTERFACE
# -------------------------------------------------------------------------
st.title("🥛 DairyFusion AI — Yoghurt Cup Defect Inspection & RAG System")
st.caption("YOLOv11 Object Detection • FAISS Semantic Vector Search • LLM Quality Assurance Reporting")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Live Defect Inspection",
    "📚 Defect Knowledge Base",
    "📊 Dataset Distribution",
    "📈 Model Performance"
])

# --- TAB 1: UPLOAD, DETECT, RAG SUMMARY & DOWNLOAD ---
with tab1:
    col_up, col_samp = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader("Upload Yoghurt Cup Image", type=["jpg", "jpeg", "png"])
    with col_samp:
        test_dir = os.path.join(APP_DIR, "archive", "test", "test", "images")
        sample_file = None
        if os.path.exists(test_dir):
            test_list = sorted([f for f in os.listdir(test_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            sample_file = st.selectbox("Or Pick Test Sample", ["None"] + test_list)

    image_source = None
    image_name = None
    if uploaded_file:
        image_source = np.array(Image.open(uploaded_file).convert("RGB"))
        image_name = uploaded_file.name
    elif sample_file and sample_file != "None":
        image_source = np.array(Image.open(os.path.join(test_dir, sample_file)).convert("RGB"))
        image_name = sample_file

    if image_source is not None:
        h, w, _ = image_source.shape
        results = yolo_model.predict(
            source=cv2.cvtColor(image_source, cv2.COLOR_RGB2BGR),
            imgsz=640,
            conf=conf_thresh,
            verbose=False
        )[0]

        annotated_img = cv2.cvtColor(results.plot(), cv2.COLOR_BGR2RGB)
        detections = []

        for box in results.boxes:
            cid = int(box.cls[0])
            cls_name = yolo_model.names[cid]
            conf = round(float(box.conf[0]) * 100, 2)
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            xc, yc = ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h
            area_pct = round((((x2 - x1) * (y2 - y1)) / (w * h)) * 100, 2)
            horiz = "left" if xc < 0.38 else ("right" if xc > 0.62 else "center")
            vert = "top" if yc < 0.38 else ("bottom" if yc > 0.62 else "middle")

            detections.append({
                "Class": cls_name,
                "Confidence (%)": conf,
                "Location": f"{vert}-{horiz}",
                "Area (%)": area_pct
            })

        # Display Images Side-by-Side
        c1, c2 = st.columns(2)
        c1.image(image_source, caption=f"Original Image ({image_name})", use_container_width=True)
        c2.image(annotated_img, caption=f"YOLOv11 Predictions ({len(detections)} detected)", use_container_width=True)

        # Semantic Search & RAG Summary
        retrieved_ctx = retrieve_relevant_defects(detections, embedder, faiss_index, top_k=1)
        verdict, rag_summary = generate_defect_summary(image_name, detections, retrieved_ctx, use_llm=use_llm)

        st.markdown("---")
        if verdict == "PASS":
            st.markdown(f"<div class='verdict-pass'>✅ QUALITY VERDICT: {verdict} — Cup verified clean.</div>", unsafe_allow_html=True)
        elif verdict == "REVIEW":
            st.markdown(f"<div class='verdict-review'>⚠️ QUALITY VERDICT: {verdict} — Minor anomaly detected; operator review advised.</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='verdict-reject'>🛑 QUALITY VERDICT: {verdict} — Critical/High-severity defect detected!</div>", unsafe_allow_html=True)

        col_left, col_right = st.columns([1, 1.3])
        with col_left:
            st.subheader("🎯 Detected Classes & Confidence")
            if detections:
                st.dataframe(pd.DataFrame(detections), use_container_width=True, hide_index=True)
            else:
                st.info("No detections above current confidence threshold.")

            if retrieved_ctx:
                st.subheader("🔎 FAISS Semantic Search Matches")
                df_matches = pd.DataFrame(retrieved_ctx)[["class_name", "category", "severity", "similarity_score"]]
                st.dataframe(df_matches, use_container_width=True, hide_index=True)

        with col_right:
            st.subheader("🤖 RAG-Generated Defect Summary")
            st.markdown(rag_summary)

        # Download Inspection Summary
        report_content = (
            f"# DairyFusion AI Quality Inspection Report\n"
            f"- **Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- **Image:** {image_name}\n"
            f"- **Verdict:** {verdict}\n\n"
            f"## Defect Summary\n{rag_summary}\n\n"
            f"## Raw Detections\n{json.dumps(detections, indent=2)}"
        )
        # st.download_button(
        #     label="📥 Download Inspection Summary (.md)",
        #     data=report_content,
        #     file_name=f"Inspection_{os.path.splitext(image_name)[0]}.md",
        #     mime="text/markdown"
        # )
    else:
        st.info("👆 Upload a yoghurt cup image or select a sample from the dropdown to begin inspection.")

# --- TAB 2: STRUCTURED DEFECT KNOWLEDGE BASE ---
with tab2:
    st.subheader("📚 Structured 12-Class Yoghurt Defect Knowledge Base")
    st.caption("Indexed in FAISS using `sentence-transformers/all-MiniLM-L6-v2` embeddings for semantic retrieval.")
    st.dataframe(pd.DataFrame(DEFECT_KNOWLEDGE_BASE), use_container_width=True, hide_index=True)

# --- TAB 3: DATASET CLASS DISTRIBUTION ---
with tab3:
    st.subheader("📊 Dataset Class Distribution")
    label_folder = os.path.join(APP_DIR, "archive", "train_balanced", "train_balanced", "labels")
    if os.path.exists(label_folder):
        counts = {name: 0 for name in CLASS_NAMES.values()}
        for fname in os.listdir(label_folder):
            if fname.endswith(".txt"):
                with open(os.path.join(label_folder, fname)) as f:
                    for line in f:
                        if line.strip():
                            cid = int(line.split()[0])
                            if cid in CLASS_NAMES:
                                counts[CLASS_NAMES[cid]] += 1
        df_counts = pd.DataFrame(list(counts.items()), columns=["Class Name", "Instance Count"])
        st.plotly_chart(
            px.bar(df_counts, x="Class Name", y="Instance Count", color="Class Name", title="Training Set Class Frequency"),
            use_container_width=True
        )
    else:
        st.info("Place your `archive` folder inside the project directory to view dataset class distribution.")

# --- TAB 4: MODEL PERFORMANCE METRICS ---
with tab4:
    st.subheader("📈 YOLOv11 Validation Performance")
    results_path = os.path.join(APP_DIR, "results.csv")
    if os.path.exists(results_path):
        df_res = pd.read_csv(results_path)
        df_res.columns = [c.strip() for c in df_res.columns]
        last = df_res.iloc[-1]

        p, r = float(last["metrics/precision(B)"]), float(last["metrics/recall(B)"])
        f1 = 2 * p * r / max(p + r, 1e-6)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", f"{p*100:.2f}%")
        m2.metric("Recall", f"{r*100:.2f}%")
        m3.metric("F1-Score", f"{f1*100:.2f}%")
        m4.metric("mAP@0.50", f"{float(last['metrics/mAP50(B)'])*100:.2f}%")

        st.plotly_chart(
            px.line(
                df_res, x="epoch",
                y=["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)"],
                title="Precision, Recall & mAP@50 Across Training Epochs"
            ),
            use_container_width=True
        )
    else:
        st.info("Place `results.csv` in the project directory to view training metrics.")