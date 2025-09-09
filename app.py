import streamlit as st
import time
import tempfile
import os
import pandas as pd
import plotly.express as px
from core.ocr import extract_text_from_image, DEFAULT_ENGINE
from core.nlp import normalize_text, find_medicines, parse_dosage_from_chunk
from core.verifier import verify_mentions, load_vocab
from core.ai_explainer import generate_ai_suggestions

# ---------------------- Page Config & CSS ----------------------
st.set_page_config(page_title="AI Prescription Verifier", layout="wide",
                   initial_sidebar_state="expanded", page_icon="🩺")

# Custom CSS for full black background and contrasting text
st.markdown("""
    <style>
    .stApp {
        background-color: #000000;
        color: #ffffff;
    }
    .stSidebar {
        background-color: #111111;
        color: #ffffff;
    }
    .header {
        color: #00ffff; 
        font-weight: bold; 
        font-size: 28px;
    }
    .subheader {
        color: #ffcc00;
        font-weight: bold;
    }
    .badge-valid {
        color: #00ff00; 
        font-weight: bold;
    }
    .badge-probable {
        color: #ffa500; 
        font-weight: bold;
    }
    .badge-low {
        color: #ff4500; 
        font-weight: bold;
    }
    .stButton>button {
        background-color: #222222;
        color: #00ffff;
        border: 1px solid #00ffff;
    }
    .stDownloadButton>button {
        background-color: #222222;
        color: #00ff00;
        border: 1px solid #00ff00;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------- Sidebar ----------------------
with st.sidebar:
    st.markdown("<h2 class='header'>AI Prescription Verifier</h2>", unsafe_allow_html=True)
    st.write("Hackathon demo mode")
    engine = st.selectbox("OCR Engine", ["granite", "tesseract"], index=0)
    st.markdown("---")
    score_cutoff = st.slider("Match confidence cutoff", 50, 95, 70)
    show_raw = st.checkbox("Show raw extracted text", value=False)
    st.markdown("---")
    st.write("Export last results")
    export_csv = st.button("Export last results (CSV)")

# ---------------------- Top Section ----------------------
col1, col2 = st.columns([8, 3])
with col1:
    st.markdown("<h2 class='header'>🩺 AI Medical Prescription Verifier — Hackathon UI</h2>", unsafe_allow_html=True)
    st.markdown("<h4 class='subheader'>Granite Vision OCR + NLP + Verifier — polished Streamlit demo</h4>", unsafe_allow_html=True)
with col2:
    if os.path.exists("assets/logo.png"):
        st.image("assets/logo.png", width=90)

st.markdown("---")

# ---------------------- File Upload ----------------------
uploaded = st.file_uploader("Upload prescription image (drag & drop)", type=["png","jpg","jpeg","pdf"], accept_multiple_files=False)

if "last_results" not in st.session_state:
    st.session_state["last_results"] = None
if "last_raw" not in st.session_state:
    st.session_state["last_raw"] = ""

# ---------------------- Progress Steps ----------------------
def show_progress_steps(steps, current_index):
    cols = st.columns(len(steps))
    for i, s in enumerate(steps):
        if i < current_index:
            cols[i].markdown(f"✅ {s}")
        elif i == current_index:
            cols[i].markdown(f"➡️ {s}")
        else:
            cols[i].markdown(f"⏳ {s}")

# ---------------------- Main Processing ----------------------
if uploaded:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1])
    tmp.write(uploaded.getbuffer())
    tmp.flush()
    tmp_path = tmp.name
    st.image(tmp_path, caption="Uploaded prescription preview", use_column_width=True)

    st.markdown("<h3 class='subheader'>Processing pipeline</h3>", unsafe_allow_html=True)
    steps = ["OCR", "NLP / Extraction", "DB Verification", "AI Suggestions"]
    show_progress_steps(steps, 0)

    # OCR Step
    with st.spinner("Running OCR (this may take a few seconds)..."):
        try:
            raw_text = extract_text_from_image(tmp_path, engine=engine)
        except Exception as e:
            st.error("OCR failed: " + str(e))
            raw_text = ""
    st.session_state["last_raw"] = raw_text
    show_progress_steps(steps, 1)
    time.sleep(0.4)

    # Show raw text if checkbox enabled
    if show_raw:
        st.subheader("Raw extracted text")
        st.text_area("raw", raw_text, height=220)

    # NLP Extraction
    st.markdown("<h3 class='subheader'>🔎 Extracted candidates & parsing</h3>", unsafe_allow_html=True)
    vocab = load_vocab()
    matches = find_medicines(raw_text, vocab, score_cutoff=score_cutoff)
    enriched = []
    for chunk, med, score in matches:
        dosage, freq = parse_dosage_from_chunk(chunk)
        enriched.append({"chunk": chunk, "med": med, "score": score, "dosage": dosage, "freq": freq})

    if enriched:
        cols = st.columns(2)
        for i, info in enumerate(enriched):
            c = cols[i % 2]
            with c:
                st.markdown(f"### {info['med']}")
                st.markdown(f"Detected: {info['chunk']}")
                st.markdown(f"Dosage: {info['dosage'] or '—'}  •  Frequency: {info['freq'] or '—'}")
                # Colored badges
                if info['score'] >= 85:
                    badge_html = f"<span class='badge-valid'>✔ Valid</span>"
                elif info['score'] >= 70:
                    badge_html = f"<span class='badge-probable'>⚠ Probable</span>"
                else:
                    badge_html = f"<span class='badge-low'>❌ Low confidence</span>"
                st.markdown(badge_html, unsafe_allow_html=True)
    else:
        st.info("No confident medicine matches found. Try changing engine or increasing image quality.")

    show_progress_steps(steps, 2)
    time.sleep(0.3)

    # Verification
    verification = verify_mentions([(e["chunk"], e["med"], e["score"]) for e in enriched])
    st.markdown("<h3 class='subheader'>✅ Verification Summary</h3>", unsafe_allow_html=True)
    summary_rows = []
    for v in verification:
        status_text = v["status"]
        summary_rows.append({"medicine": v["med"], "status": status_text, "chunk": v["chunk"], "score": v["score"]})
        if v["status"] == "valid":
            st.success(f"{v['med']} — {v['chunk']}")
        else:
            st.error(f"{v['med']} — {v['chunk']}")

    show_progress_steps(steps, 3)
    time.sleep(0.3)

    # AI Suggestions
    st.markdown("<h3 class='subheader'>💡 AI Suggestions & Explanations</h3>", unsafe_allow_html=True)
    try:
        ai_notes = generate_ai_suggestions(raw_text, verification)
        st.info(ai_notes)
    except Exception as e:
        st.warning("AI suggestion module failed or not configured: " + str(e))
        st.info("Fallback: Please verify medicines manually.")

    st.markdown("---")

    # KPI Metrics
    kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
    total_detected = len(enriched)
    valid_count = len([r for r in verification if r["status"] == "valid"])
    unknown_count = len([r for r in verification if r["status"] != "valid"])
    kpi_col1.metric("Total candidates", total_detected)
    kpi_col2.metric("Valid", valid_count)
    kpi_col3.metric("Unknown/Warning", unknown_count)

    # Pie chart
    df_chart = pd.DataFrame(summary_rows) if summary_rows else pd.DataFrame([{"medicine":"None","status":"none","chunk":"-","score":0}])
    fig = px.pie(df_chart, names="status", title="Verification distribution", color_discrete_map={
        "valid": "#00ff00",
        "unknown": "#ffa500",
        "none": "#888888"
    })
    fig.update_layout(paper_bgcolor="black", plot_bgcolor="black", font_color="white")
    st.plotly_chart(fig, use_container_width=True)
    st.session_state["last_results"] = df_chart

    # Export buttons
    cols_export = st.columns([1,1,6])
    if cols_export[0].button("Download CSV"):
        csv_bytes = df_chart.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv_bytes, file_name="verification_results.csv", mime="text/csv")
    if cols_export[1].button("Download Excel"):
        towrite = pd.ExcelWriter("temp_results.xlsx", engine="openpyxl")
        df_chart.to_excel(towrite, index=False, sheet_name="results")
        towrite.save()
        with open("temp_results.xlsx","rb") as f:
            st.download_button("Download Excel", f.read(), file_name="verification_results.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.markdown("<i>Tip: Use the engine selector on the left to switch between Granite Vision (recommended) and local Tesseract (fallback).</i>", unsafe_allow_html=True)

# Export last results from sidebar
if export_csv and st.session_state.get("last_results") is not None:
    df = st.session_state["last_results"]
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("Export CSV", csv_bytes, file_name="verification_results.csv", mime="text/csv")

st.markdown("---")
st.markdown("<p style='color:#888888;'>Built for CognitiveX Hackathon • Team: Vimal / Hari / Vishnu</p>", unsafe_allow_html=True)
