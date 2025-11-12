🩺 CareSight — Patient Readmission Prediction Dashboard

CareSight is an interactive Streamlit dashboard that predicts 30-day patient readmission risk using machine learning models.
It lets users generate synthetic patient data, train predictive models, and visualize readmission probabilities through a clean, intuitive interface.

🚀 Quick Start (Windows / PowerShell)
1. (Optional) Create and activate a virtual environment
# Create virtual environment
python -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

2. Install dependencies
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

3. Run CareSight
Option 1: Interactive mode (shows logs)
streamlit run app.py

Option 2: Background mode (runs silently)
Start-Process -FilePath 'python' -ArgumentList '-m','streamlit','run','app.py','--server.port','8501','--server.address','127.0.0.1' -NoNewWindow


Once started, open your browser at:
👉 http://127.0.0.1:8501

💾 Notes

The app automatically creates or reuses a models.pkl file in the working directory during model training.

If you see a warning about opencv-python and numpy compatibility:

Downgrade NumPy to a compatible version (e.g. numpy==2.2.6), or

Remove opencv-python if not needed.

🎨 Branding

App title and metadata are updated to reflect the CareSight identity.

The UI emphasizes clarity, accessibility, and real-time insights for healthcare analytics.