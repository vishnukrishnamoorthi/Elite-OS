# AI Medical Prescription Verifier — Full Hackathon Project

This project uses either IBM Granite Vision (via Hugging Face transformers) or local Tesseract OCR for prescription text extraction,
plus an NLP + verification pipeline and a polished Streamlit UI.

Quick start:
1. Create & activate venv
   - Windows (cmd):
     python -m venv .venv
     .venv\Scripts\activate.bat
2. Install deps:
     pip install -r requirements.txt
3. Initialize DB:
     python tools/init_db.py
4. Run:
     streamlit run app.py

Notes:
- Granite Vision model will download on first run if chosen (requires internet and sufficient disk).
- If you prefer local Tesseract, install it and set environment variable TESSERACT_CMD or ensure it's in PATH.
