🩺 CareSight — Patient Readmission Prediction System

CareSight is a Streamlit-based dashboard that predicts 30-day patient readmission risk using machine learning techniques.
The system simulates hospital patient data, trains multiple classification models, and presents results through an interactive, analytics-driven interface designed for interpretability and performance comparison.

🧩 Features

Synthetic Data Generation: Automatically creates diverse patient records with demographics, vitals, medical history, and hospitalization details.

Preprocessing Pipeline: Handles missing values, categorical encoding, and feature normalization for robust model input.

Model Training and Evaluation:
Includes baseline and advanced models such as:

Logistic Regression

Random Forest

XGBoost

Interactive Dashboard:
Visualizes patient risk predictions, model metrics (accuracy, precision, recall, F1-score), and feature importance in real time.

Persistent Model Storage: Trained models are saved as models.pkl for future reuse without retraining.

⚙️ Installation & Setup
1. (Optional) Create and activate a virtual environment

python -m venv .venv
.\.venv\Scripts\Activate.ps1

2. Install dependencies

pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

3. Launch the application

streamlit run app.py

Open your browser and navigate to:
👉 http://127.0.0.1:8501

🧠 Tech Stack

Frontend: Streamlit (interactive visualization and UI)

Backend: Python 3.13

Machine Learning: scikit-learn, XGBoost, pandas, NumPy

Visualization: Matplotlib, Plotly, Seaborn

🧪 Model Workflow

Data Generation: Create synthetic patient data with configurable sample sizes.

Preprocessing: Encode categorical features, normalize numerical fields, and handle missing data.

Model Training: Train multiple ML models on the dataset and compute evaluation metrics.

Prediction: Predict individual patient readmission risk and display confidence scores.

Visualization: Show feature importances and model comparisons for interpretability.

🗂️ File Structure

CareSight/
│
├── app.py                  # Main Streamlit app
├── models.pkl              # Serialized trained models
├── requirements.txt        # Project dependencies
├── data/                   # (Optional) Stored or generated data
└── utils/                  # Helper functions (data processing, training, etc.)

⚠️ Notes

The app automatically generates and caches models in models.pkl after initial training.

If you encounter dependency issues (e.g., opencv-python vs numpy), downgrade NumPy to a compatible version such as:

pip install numpy==2.2.6

or remove opencv-python if unused.

📊 Future Enhancements

Integration of real-world EHR (Electronic Health Record) datasets.

Support for deep learning models (e.g., TabNet, LSTM).

Advanced interpretability using SHAP or LIME.

Secure data handling for HIPAA/GDPR compliance.

🩵 Branding

All titles, headers, and metadata are aligned with CareSight’s identity, emphasizing clarity, clinical relevance, and data-driven insight.
