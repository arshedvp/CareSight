# CareSight

CareSight — Patient Readmission Prediction System

CareSight is a Streamlit-based dashboard for predicting 30-day patient readmission risk using ML models. This repo contains a demo app that generates synthetic patient data, trains simple models, and provides an interactive UI to evaluate patient risk.

## Quick start (Windows / PowerShell)

1. (Optional) Create and activate a virtual environment:

```powershell
# create venv
C:/Users/arshe/AppData/Local/Programs/Python/Python313/python.exe -m venv .venv
# activate
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
C:/Users/arshe/AppData/Local/Programs/Python/Python313/python.exe -m pip install --upgrade pip setuptools wheel
C:/Users/arshe/AppData/Local/Programs/Python/Python313/python.exe -m pip install -r requirements.txt
```

3. Run CareSight (Streamlit):

```powershell
# interactive (shows logs)
C:/Users/arshe/AppData/Local/Programs/Python/Python313/python.exe -m streamlit run app.py

# or detached (returns immediately)
Start-Process -FilePath 'C:/Users/arshe/AppData/Local/Programs/Python/Python313/python.exe' -ArgumentList '-m','streamlit','run','app.py','--server.port','8501','--server.address','127.0.0.1' -NoNewWindow
```

Open the app at: http://127.0.0.1:8501

## Notes
- The app will create or reuse `models.pkl` in the working directory when training models.
- If you see a dependency warning about `opencv-python` vs `numpy`, either downgrade numpy to a compatible version (e.g., `numpy==2.2.6`) or adjust/remove opencv from the environment.

## Branding
- App title and metadata have been updated to use the CareSight name.
