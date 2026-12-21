import os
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

# ---------------------------------------------------------------------------
# 1. PAGE CONFIG & STYLING
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DairyFusion AI | Quality Inspection & RAG System",
    page_icon="🥛",
    layout="wide"
)

st.markdown("""
<style>
    .verdict-pass { background-color: #1b4332; color: #d8f3dc; padding: 12px 16px; border-radius: 6px; font-weight: 600; border-left: 5px solid #40916c; }
    .verdict-review { background-color: #5c4716; color: #fff3b0; padding: 12px 16px; border-radius: 6px; font-weight: 600; border-left: 5px solid #e9c46a; }
    .verdict-reject { background-color: #590d22; color: #ffccd5; padding: 12px 16px; border-radius: 6px; font-weight: 600; border-left: 5px solid #e63946; }
</style>
""", unsafe_allow_html=True)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "best.pt")
RESULTS_CSV = os.path.join(APP_DIR, "results.csv")

# ---------------------------------------------------------------------------
# 2. ENRICHED 12-CLASS KNOWLEDGE BASE
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE = [
    {
        "class_name": "cup",
        "category": "Primary Container / Reference Object",
        "severity": "None",
        "root_cause": "Standard yoghurt cup container detected on the inspection line.",
        "action": "No corrective action required. Continue normal packaging flow.",
        "immediate_containment": "None required.",
        "preventive_action": "Continue routine vision camera calibration checks.",
        "escalation": "None",
        "compliance_note": "Standard container within visual specification."
    },
    {
        "class_name": "dustparticle",
        "category": "Physical Foreign Matter Contamination",
        "severity": "High",
        "root_cause": "Airborne dust settling during filling, inadequate HEPA filtration, or unsealed packaging storage.",
        "action": "Quarantine batch, inspect air filtration units, and perform surface sanitization around the filler.",
        "immediate_containment": "Hold affected cup and the surrounding 15–20 cups in the same lane for visual re-inspection.",
        "preventive_action": "Verify positive air pressure in the filling room and check HEPA filter replacement schedule.",
        "escalation": "Notify Shift QA Lead and Maintenance Technician.",
        "compliance_note": "Physical contamination risk under HACCP/GMP food safety controls."
    },
    {
        "class_name": "eyelash",
        "category": "Biological / Personnel Contamination",
        "severity": "Critical",
        "root_cause": "Operator hygiene breach or missing protective face/eye gear over open filling lines.",
        "action": "Reject cup immediately, alert QA supervisor, and audit PPE compliance on the line.",
        "immediate_containment": "Discard affected unit into the locked reject bin and pause lane for surrounding-unit audit.",
        "preventive_action": "Enforce face-shield/hairnet checks at the airlock entrance before each shift.",
        "escalation": "Immediate escalation to QA Supervisor and Line Manager.",
        "compliance_note": "Zero-tolerance foreign matter; violates GMP personnel hygiene standards."
    },
    {
        "class_name": "hair",
        "category": "Biological / Personnel Contamination",
        "severity": "Critical",
        "root_cause": "Improper hairnet usage or loose garments near the open yoghurt filling station.",
        "action": "Reject unit immediately, inspect adjacent cups in the batch, and reinforce GMP hygiene protocols.",
        "immediate_containment": "Quarantine and reject affected unit; inspect ±10 adjacent cups before and after the event.",
        "preventive_action": "Conduct pre-shift grooming/PPE verification and inspect protective hoods/covers above the filler.",
        "escalation": "Immediate escalation to QA Supervisor and Production Shift Head.",
        "compliance_note": "Zero-tolerance biological contamination under HACCP / FSSAI / ISO 22000 GMP."
    },
    {
        "class_name": "insect",
        "category": "Biological / Pest Contamination",
        "severity": "Critical",
        "root_cause": "Breach in facility pest barriers, open doors, or compromised raw ingredient storage.",
        "action": "Halt production line immediately, quarantine entire lot, and trigger emergency pest control inspection.",
        "immediate_containment": "STOP line, place full batch on QA hold, and isolate affected conveyor zone.",
        "preventive_action": "Inspect air curtains, insectocutors, drain traps, and door seals across the filling hall.",
        "escalation": "Immediate escalation to Plant Manager, QA Head, and Pest Control Vendor.",
        "compliance_note": "Critical food safety breach; batch release prohibited pending full investigation."
    },
    {
        "class_name": "plasticparticle",
        "category": "Physical Foreign Matter Contamination",
        "severity": "Critical",
        "root_cause": "Mechanical wear on plastic chutes, conveyor guides, or damaged cup rims during denesting.",
        "action": "Stop line, inspect denester and sealing dies for shaving/wear, and reject affected units.",
        "immediate_containment": "Halt filler, hold units produced since the last clean check, and inspect chutes/guides.",
        "preventive_action": "Schedule preventive maintenance inspection on plastic wear-strips and denester blades.",
        "escalation": "Immediate escalation to QA Supervisor and Maintenance Engineer.",
        "compliance_note": "Sharp/hard foreign body hazard (choking/injury risk) under HACCP CCP controls."
    },
    {
        "class_name": "overfill",
        "category": "Fill-Level Process Defect",
        "severity": "Medium",
        "root_cause": "Filling nozzle valve lag, elevated product pressure, or miscalibrated volumetric piston.",
        "action": "Hold for seal integrity check; recalibrate filler head timing and verify net weight.",
        "immediate_containment": "Divert unit to rework/review lane and check foil lid seal for yoghurt squeeze-out.",
        "preventive_action": "Recalibrate volumetric filler stroke and inspect pneumatic valve seals.",
        "escalation": "Report to Line Operator and In-Process QA Technician.",
        "compliance_note": "Seal failure risk and giveaway loss; check net-weight tolerance logs."
    },
    {
        "class_name": "underfill",
        "category": "Fill-Level Process Defect",
        "severity": "Medium",
        "root_cause": "Nozzle clogging, air pockets in feed hopper, or low product supply pressure.",
        "action": "Reject for net-weight non-compliance; purge air from feed line and inspect nozzle orifice.",
        "immediate_containment": "Reject affected unit and checkweight the next 5 consecutive cups on the same nozzle.",
        "preventive_action": "Bleed air from the hopper manifold and verify CIP cleaning of filling nozzles.",
        "escalation": "Report to Line Operator and In-Process QA Technician.",
        "compliance_note": "Regulatory net-weight labeling compliance failure if shipped."
    },
    {
        "class_name": "foam",
        "category": "Process / Texture Defect",
        "severity": "Low",
        "root_cause": "Excessive agitation during pumping or air entrainment at the filling nozzle.",
        "action": "Review unit visually; reduce pump shear speed and verify anti-foam filling nozzle angle.",
        "immediate_containment": "Flag unit for visual review; verify whether foam affects foil seal cleanliness.",
        "preventive_action": "Lower pump RPM, inspect gasket leaks pulling air, and optimize nozzle fill angle.",
        "escalation": "Log in Shift Process Sheet for Operator review.",
        "compliance_note": "Cosmetic/quality variance; typically non-hazardous unless seal is compromised."
    },
    {
        "class_name": "residue",
        "category": "Process / Cleanliness Defect",
        "severity": "Medium",
        "root_cause": "Drips from worn filling nozzle or splashing during high-speed cup indexing.",
        "action": "Inspect rim seal integrity (risk of spoilage); wipe/service nozzle tip and adjust indexing speed.",
        "immediate_containment": "Hold unit and perform squeeze/vacuum seal test on rim area.",
        "preventive_action": "Replace worn nozzle drip-stop seals and tune conveyor indexing acceleration.",
        "escalation": "Notify Line Operator and QA Technician.",
        "compliance_note": "Contaminated rim prevents hermetic sealing, reducing shelf life."
    },
    {
        "class_name": "waterbubble",
        "category": "Process / Surface Defect",
        "severity": "Low",
        "root_cause": "Condensation dripping or trapped air bubbles rising to the yoghurt surface.",
        "action": "Monitor environmental humidity in the filling zone; flag for quality trend review.",
        "immediate_containment": "Monitor next batch for overhead condensation dripping.",
        "preventive_action": "Check HVAC dehumidification and insulate cold overhead piping.",
        "escalation": "Log trend for Shift QA review.",
        "compliance_note": "Minor quality/appearance defect; monitor if persistent (condensation can carry microbes)."
    },
    {
        "class_name": "waterlayer",
        "category": "Process / Syneresis Defect",
        "severity": "Medium",
        "root_cause": "Whey separation (syneresis) due to temperature fluctuation, improper incubation, or low stabilizer.",
        "action": "Verify cold-chain temperature logs and check stabilizer dosing in the upstream batch.",
        "immediate_containment": "Hold sample cups from this batch for texture/pH lab verification.",
        "preventive_action": "Audit cold-room storage temperatures, incubation pH cutoff, and stabilizer mixing.",
        "escalation": "Notify QA Lab Technician and Batching Operator.",
        "compliance_note": "Product quality defect affecting consumer acceptance and shelf stability."
    }
]

# ---------------------------------------------------------------------------
# 3. BUILT-IN INSPECTION VERDICT LOGIC
# ---------------------------------------------------------------------------
def determine_verdict(detections, retrieved_context):
    """Returns PASS, REVIEW, or REJECT based on detected defects and severity."""
    defects = [d for d in detections if d["Class"] != "cup"]
    severities = [c["severity"] for c in retrieved_context if c["class_name"] != "cup"]

    if not defects:
        return "PASS"
    if any(s in ["Critical", "High"] for s in severities):
        return "REJECT"
    return "REVIEW"

# ---------------------------------------------------------------------------
# 4. CACHED MODEL & RAG RESOURCE LOADERS
# ---------------------------------------------------------------------------
@st.cache_resource
def load_yolo_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return YOLO(MODEL_PATH)

@st.cache_resource
def load_rag_index():
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    corpus = [
        f"{item['class_name']}: {item['category']} | Severity: {item['severity']} | "
        f"Cause: {item['root_cause']} | Action: {item['action']}"
        for item in KNOWLEDGE_BASE
    ]
    embeddings = embedder.encode(corpus, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return embedder, index

@st.cache_resource
def load_llm():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map="cpu"
    )
    return tokenizer, model

def retrieve_context(detected_classes, embedder, index):
    retrieved = []
    seen = set()
    kb_map = {item["class_name"]: item for item in KNOWLEDGE_BASE}

    for cls_name in detected_classes:
        if cls_name in seen:
            continue
        seen.add(cls_name)
        if cls_name in kb_map:
            entry = dict(kb_map[cls_name])
            entry["similarity_score"] = 1.00
            retrieved.append(entry)
        else:
            q_vec = embedder.encode([cls_name], normalize_embeddings=True).astype("float32")
            scores, idxs = index.search(q_vec, 1)
            entry = dict(KNOWLEDGE_BASE[idxs[0][0]])
            entry["similarity_score"] = round(float(scores[0][0]), 3)
            retrieved.append(entry)
    return retrieved

def get_spatial_location(x_center, y_center):
    horiz = "left" if x_center < 0.33 else ("right" if x_center > 0.66 else "center")
    vert = "top" if y_center < 0.33 else ("bottom" if y_center > 0.66 else "middle")
    return f"{vert}-{horiz}"

def generate_defect_summary(image_name, detections, retrieved_context, use_llm=False):
    verdict = determine_verdict(detections, retrieved_context)
    defect_items = [c for c in retrieved_context if c["class_name"] != "cup"]

    if not use_llm:
        lines = [
            f"### QA Inspection Report — `{image_name}`",
            f"**Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
            f"**Disposition:** **{verdict}**  ",
            f"**Defects Flagged:** {len(defect_items)}",
            ""
        ]
        if not defect_items:
            lines.append("No manufacturing or contamination defects were detected on the yoghurt cup.")
        else:
            lines.append("#### Detected Issues & Corrective Actions")
            for item in defect_items:
                cls_dets = [d for d in detections if d["Class"] == item["class_name"]]
                count = len(cls_dets)
                best_det = max(cls_dets, key=lambda x: x["Confidence (%)"]) if cls_dets else None
                det_summary = (
                    f"{count} instance(s) | Peak Confidence: **{best_det['Confidence (%)']}%** | "
                    f"Location: `{best_det['Location']}` | Area: **{best_det['Area (%)']}%**"
                    if best_det else "Retrieved via semantic match"
                )

                lines.append(
                    f"##### `{item['class_name']}` — {item['category']} (Severity: **{item['severity']}**)\n"
                    f"- **Detection Details:** {det_summary}\n"
                    f"- **Probable Root Cause:** {item['root_cause']}\n"
                    f"- **Immediate Containment:** {item['immediate_containment']}\n"
                    f"- **Corrective Action:** {item['action']}\n"
                    f"- **Preventive Measure:** {item['preventive_action']}\n"
                    f"- **Escalation & Owner:** {item['escalation']}\n"
                    f"- **Food Safety / Compliance Note:** {item['compliance_note']}\n"
                )
        return verdict, "\n".join(lines)

    tokenizer, llm_model = load_llm()
    context_text = "\n".join([
        f"- {c['class_name']} (Severity: {c['severity']}): Cause={c['root_cause']} "
        f"Containment={c['immediate_containment']} Action={c['action']} "
        f"Prevention={c['preventive_action']} Escalation={c['escalation']}"
        for c in retrieved_context if c["class_name"] != "cup"
    ])
    messages = [
        {"role": "system", "content": "You are a dairy QA engineer writing a clear, structured inspection summary."},
        {"role": "user", "content": f"Image: {image_name}\nVerdict: {verdict}\nContext:\n{context_text}\nWrite a detailed QA summary with root cause, immediate containment, corrective action, and preventive measures."}
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt").to(llm_model.device)

    with torch.no_grad():
        output_ids = llm_model.generate(
            **inputs,
            max_new_tokens=220,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return verdict, generated_text

# ---------------------------------------------------------------------------
# 5. SIDEBAR CONTROLS & INITIALIZATION
# ---------------------------------------------------------------------------
st.sidebar.title("🥛 DairyFusion AI")
st.sidebar.caption("YOLOv11 + FAISS RAG Quality Assurance")

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 0.95, 0.25, 0.05)
use_llm = st.sidebar.checkbox("Enable Local LLM Report (Qwen2.5-0.5B)", value=False, help="Slower on CPU; uncheck for instant rule-grounded RAG reports.")

yolo_model = load_yolo_model()
embedder, faiss_index = load_rag_index()

st.subheader("DairyFusion AI — Yoghurt Cup Defect Inspection")
tab_inspect, tab_metrics, tab_kb = st.tabs(["🔍 Live Inspection", "📊 Model Metrics", "📚 Knowledge Base"])

# ---------------------------------------------------------------------------
# TAB 1: LIVE INSPECTION
# ---------------------------------------------------------------------------
with tab_inspect:
    uploaded_file = st.file_uploader("Upload a yoghurt cup image", type=["jpg", "jpeg", "png"])

    if uploaded_file and yolo_model is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        img_np = np.array(pil_img)

        results = yolo_model.predict(img_np, conf=conf_threshold, verbose=False)[0]
        annotated_bgr = results.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        detections = []
        detected_classes = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = yolo_model.names[cls_id]
            conf = float(box.conf[0]) * 100
            xywhn = box.xywhn[0].tolist()
            area_pct = xywhn[2] * xywhn[3] * 100
            location = get_spatial_location(xywhn[0], xywhn[1])

            detected_classes.append(cls_name)
            detections.append({
                "Class": cls_name,
                "Confidence (%)": round(conf, 2),
                "Location": location,
                "Area (%)": round(area_pct, 2)
            })

        retrieved_ctx = retrieve_context(detected_classes, embedder, faiss_index)
        verdict, summary_md = generate_defect_summary(
            uploaded_file.name, detections, retrieved_ctx, use_llm=use_llm
        )

        # Verdict Banner
        css_class = f"verdict-{verdict.lower()}"
        st.markdown(f"<div class='{css_class}'>Inspection Verdict: {verdict}</div>", unsafe_allow_html=True)
        st.write("")

        col_img, col_data = st.columns([1.2, 1])

        with col_img:
            st.subheader("Annotated Inspection Image")
            st.image(annotated_rgb, use_container_width=True)

        with col_data:
            st.subheader("Classes & Confidence")
            if detections:
                st.dataframe(pd.DataFrame(detections), use_container_width=True, hide_index=True)
            else:
                st.info("No objects detected above the selected confidence threshold.")

            # if retrieved_ctx:
            #     with st.expander("🔎 View FAISS Semantic Search Matches (RAG Details)"):
            #         df_matches = pd.DataFrame(retrieved_ctx)[
            #             ["class_name", "category", "severity", "similarity_score"]
            #         ]
            #         st.dataframe(df_matches, use_container_width=True, hide_index=True)

            st.download_button(
                label="📥 Download Inspection Summary (.md)",
                data=summary_md,
                file_name=f"qa_report_{uploaded_file.name}.md",
                mime="text/markdown"
            )

        st.markdown("---")
        st.subheader("📝 RAG-Generated Defect Summary")
        st.markdown(summary_md)

    elif yolo_model is None:
        st.error(f"Model weights not found at `{MODEL_PATH}`. Place `best.pt` in the same folder as `app.py`.")

# ---------------------------------------------------------------------------
# TAB 2: MODEL METRICS
# ---------------------------------------------------------------------------
with tab_metrics:
    if os.path.exists(RESULTS_CSV):
        df_res = pd.read_csv(RESULTS_CSV)
        df_res.columns = [c.strip() for c in df_res.columns]

        metric_cols = [c for c in ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"] if c in df_res.columns]
        if metric_cols:
            fig = px.line(df_res, x="epoch", y=metric_cols, title="YOLOv11 Validation Metrics Over Epochs")
            st.plotly_chart(fig, use_container_width=True)

        col_p1, col_p2 = st.columns(2)
        pr_path = os.path.join(APP_DIR, "BoxPR_curve.png")
        cm_path = os.path.join(APP_DIR, "confusion_matrix_normalized.png")
        if os.path.exists(pr_path):
            col_p1.image(pr_path, caption="Precision-Recall Curve", use_container_width=True)
        if os.path.exists(cm_path):
            col_p2.image(cm_path, caption="Normalized Confusion Matrix", use_container_width=True)
    else:
        st.info("`results.csv` not found in the app directory.")

# ---------------------------------------------------------------------------
# TAB 3: KNOWLEDGE BASE
# ---------------------------------------------------------------------------
with tab_kb:
    st.subheader("12-Class Dairy QA Knowledge Base")
    st.dataframe(pd.DataFrame(KNOWLEDGE_BASE), use_container_width=True, hide_index=True)