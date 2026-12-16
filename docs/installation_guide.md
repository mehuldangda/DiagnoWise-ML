# Installation & Operations Guide - DiagnoWise ML

## Prerequisites
- **OS:** Windows 10/11, macOS, or Linux
- **Python:** Version 3.10+

## Quick Start (Windows)
```cmd
.\run_app.bat
```

## Manual Setup
```bash
# 1. Clone repository
git clone https://github.com/mehuldangda/DiagnoWise-ML.git
cd DiagnoWise-ML

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-train & evaluate models
python -m ml.train
python -m ml.evaluate

# 4. Run automated tests
python -m pytest -v

# 5. Start Streamlit app
streamlit run app.py
```
Open `http://localhost:8501` in your browser.
