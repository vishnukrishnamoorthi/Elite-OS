@echo off
if not exist .venv (
    python -m venv .venv
    echo Created venv
)
call .venv\Scripts\activate.bat
pip install -r requirements.txt
python tools\init_db.py
streamlit run app.py
