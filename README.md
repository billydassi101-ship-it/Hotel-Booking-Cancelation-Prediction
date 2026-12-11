# 🏨 Hotel Booking Cancellation Prediction

An end-to-end machine learning project that predicts hotel booking cancellations (~119,000 reservations), packaged as a **production Streamlit application** deployed on **Databricks Apps**.

> The initial exploratory notebook is heavily inspired by [Farzad Nekouee](https://github.com/FarzadNekouee/Hotel_Booking_Cancellation_Prediction) (see [Acknowledgements](#-acknowledgements)). The production pipeline (`preprocessing.py`, `train.py`), Streamlit interface (`app.py`), and Databricks Apps configuration (`app.yaml`) were built from scratch.

---

## 🎯 Features
- **Leak-free training pipeline (`train.py`)**: deterministic row cleaning, stratified 80/20 split *before* computing statistics (`adr` median and `country` frequency map fitted on `X_train` only), scikit-learn `ColumnTransformer` + `OneHotEncoder` + `XGBClassifier`, serialized to `artifacts/model_bundle.joblib`.
- **Interactive web app (`app.py`)**: French-language Streamlit interface organized into 4 sections (Stay details, Guests & Room, Booking & Rate, History & Requests) returning cancellation probability (%), risk badge (`Faible < 30%`, `Modéré 30–60%`, `Élevé > 60%`), and an operational recommendation.
- **Databricks Apps ready (`app.yaml`)**: clean production `requirements.txt` and declarative startup command (`streamlit run app.py`).

---

## 📊 Dataset
- **Source**: [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Antonio, Almeida & Nunes, 2019) — two hotels in Portugal (City Hotel & Resort Hotel), arrivals between 2015 and 2017.
- **File**: `hotel_bookings.csv` (119,390 rows, 32 columns; 118,985 rows after cleaning).
- **Target**: `is_canceled` (`1` = canceled, `0` = not canceled, ~37% canceled).
- **Privacy**: contains no direct PII (no guest name, email, phone, or credit card).

---

## 📈 Results

### Production Pipeline (`train.py` — leak-free split, 25 features)
Evaluated on the stratified 20% test set (23,797 bookings, class `1` = canceled):

| Model | Accuracy | **F1-score (Class 1)** | **ROC AUC** |
|---|---:|---:|---:|
| **XGBoost (`train.py`)** | **87.20%** | **83.14%** | **94.82%** |

### Exploratory Benchmark (`hotel-booking-cancellation-prediction_5models.ipynb`)
Five classifiers tuned with `GridSearchCV` (5-fold stratified CV, optimizing F1-score for class 1):

| Model | Accuracy | Precision | Recall | **F1-score** | AUC |
|-------|---------:|----------:|-------:|-------------:|----:|
| **XGBoost** | **87.25%** | 81.08% | 85.58% | **83.27%** | **94.88%** |
| Random Forest | 86.22% | 80.15% | 83.52% | 81.80% | 93.95% |
| Gradient Boosting | 86.26% | 85.09% | 76.32% | 80.47% | 93.68% |
| Decision Tree | 83.44% | 74.65% | 83.79% | 78.96% | 91.60% |
| Logistic Regression | 78.36% | 68.10% | 78.31% | 72.85% | 87.84% |

---

## 📁 Repository Structure
```text
Hotel-Booking-Cancelation-Prediction/
├── app.py                                                # Streamlit production app
├── app.yaml                                              # Databricks Apps startup config
├── train.py                                              # Reproducible training & evaluation script
├── preprocessing.py                                      # Shared cleaning & feature transforms
├── requirements.txt                                      # Production dependencies
├── artifacts/
│   └── model_bundle.joblib                               # Trained Pipeline + fitted stats
├── hotel-booking-cancellation-prediction_5models.ipynb   # Exploratory 5-model benchmark notebook
├── hotel_bookings.csv                                    # Raw dataset
├── .gitignore
└── README.md
```

---

## 🚀 How to Run

### 1. Run the Streamlit app locally
```bash
git clone https://github.com/billydassi101-ship-it/Hotel-Booking-Cancelation-Prediction.git
cd Hotel-Booking-Cancelation-Prediction

# (optional) create a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt

# (optional) retrain and regenerate artifacts/model_bundle.joblib
python train.py

# launch the web app
streamlit run app.py
```

### 2. Deploy on Databricks Apps
1. In your Databricks workspace, create a **Git folder** pointing to this repository (`https://github.com/billydassi101-ship-it/Hotel-Booking-Cancelation-Prediction`).
2. Go to **Compute → Apps**, create or open your app, and **Deploy** from that Git folder. Databricks automatically installs `requirements.txt` and starts the app via `app.yaml`.

### 3. Exploratory Notebook
To re-run `hotel-booking-cancellation-prediction_5models.ipynb`, install `jupyter`, `matplotlib`, and `seaborn` in addition to `requirements.txt`.

---

## ⚠️ Known Limitations & Roadmap
- **Duplicate rows**: the raw dataset contains ~32,000 exact duplicate rows (not deduplicated yet), which makes test metrics slightly optimistic.
- **Validation split**: currently uses a stratified random split; a **temporal split** (train on past months, test on future arrivals) would better reflect real-world deployment.
- **Next steps for hotel deployment**:
  - Batch CSV scoring / REST API integration with hotel PMS (Opera, Mews, Cloudbeds).
  - Decision threshold optimization based on business ROI (empty room cost vs. overbooking / outreach cost).
  - Per-booking explainability (SHAP / XGBoost `pred_contribs`) and drift monitoring.

---

## 🛠️ Tech Stack
Python 3.10+, Streamlit, scikit-learn, XGBoost, Pandas, NumPy, Joblib, Databricks Apps.

## 🙏 Acknowledgements
- The exploratory notebook (`hotel-booking-cancellation-prediction_5models.ipynb`) is heavily inspired by [Farzad Nekouee](https://github.com/FarzadNekouee)'s [Hotel Booking Cancellation Prediction](https://github.com/FarzadNekouee/Hotel_Booking_Cancellation_Prediction) repository (extended here with Logistic Regression, Gradient Boosting, and frequency encoding of `country`).
- Dataset: N. Antonio, A. de Almeida, L. Nunes, *Hotel booking demand datasets*, Data in Brief, 22 (2019) 41–49.

Made with ❤️ by Samuel DASSI
