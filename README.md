# 🏨 Hotel Booking Cancellation Prediction

## 📌 Project Overview
This project predicts hotel booking cancellations using a real-world dataset of ~119,000 reservations. It follows a full data science pipeline: data exploration, cleaning, feature engineering, encoding, and comparison of 5 tuned classifiers to identify the best model for predicting whether a booking will be canceled.

> This work is heavily inspired by the notebook of [Farzad Nekouee](https://github.com/FarzadNekouee/Hotel_Booking_Cancellation_Prediction). See [Acknowledgements](#-acknowledgements).

## 📊 Dataset
- **Source**: [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Antonio, Almeida & Nunes, 2019). Two hotels in Portugal (City Hotel and Resort Hotel), arrivals between 2015 and 2017
- **File**: `hotel_bookings.csv` (119,390 rows, 32 columns)
- **Target**: `is_canceled` (1 = canceled, 0 = not canceled), ~37% canceled
- **Features**: booking details, guest information, stay dates, room type, deposit type, distribution channel, and more

## 🔍 Project Workflow

### 1. Data Exploration
- Basic dataset information and summary statistics for numerical and categorical variables
- Identification of high-cardinality features (`country`, `agent`, `company`)
- Detection of noisy data (negative prices, zero-adult bookings, invalid children/babies counts)

### 2. Data Preprocessing
- Removal of features that leak the target (`reservation_status`, `reservation_status_date`, `assigned_room_type`) and of `arrival_date_year`
- Missing values: `children` filled with 0; `agent` and `company` dropped
- Noisy data: negative `adr` replaced by the median; rows with 0 adults or 10 children/babies removed (118,985 rows kept)
- Encoding of categorical variables:
  - Month name converted to month number
  - One-hot encoding for low-cardinality features
  - Frequency encoding for `country` (keeps the geographic signal without exploding dimensionality)
- Stratified train/test split (80/20)
- Feature scaling (`StandardScaler`, fitted on the training set only) for Logistic Regression

### 3. Model Building & Tuning
Five classifiers are tuned with `GridSearchCV` (5-fold stratified cross-validation), optimizing the **F1-score of the canceled class**:

| Model | Notes |
|-------|-------|
| Decision Tree | Baseline tree-based model, tuned with `class_weight` |
| Random Forest | Ensemble of decision trees, tuned with `class_weight` |
| XGBoost | Gradient boosting, tuned with `scale_pos_weight` |
| Logistic Regression | Linear baseline, trained on scaled features |
| Gradient Boosting | scikit-learn sequential boosting ensemble |

### 4. Model Evaluation
Accuracy, Precision, Recall, F1-score and ROC AUC for the canceled class, plus classification reports, confusion matrices, ROC curves and XGBoost feature importances.

## 📈 Results
Test set (23,797 bookings):

| Model | Accuracy | Precision | Recall | **F1-score** | AUC |
|-------|---------:|----------:|-------:|-------------:|----:|
| **XGBoost** | 87.25% | 81.08% | 85.58% | **83.27%** | 94.88% |
| Random Forest | 86.22% | 80.15% | 83.52% | 81.80% | 93.95% |
| Gradient Boosting | 86.26% | 85.09% | 76.32% | 80.47% | 93.68% |
| Decision Tree | 83.44% | 74.65% | 83.79% | 78.96% | 91.60% |
| Logistic Regression | 78.36% | 68.10% | 78.31% | 72.85% | 87.84% |

**🏆 Best model: XGBoost**, with the highest F1-score (83.27%) and AUC (94.88%), offering the best balance between correctly identifying cancellations (recall) and avoiding false alarms (precision).

Gradient Boosting stands out for the highest precision (85.09%), making it a strong candidate if minimizing false positives matters most, while XGBoost remains the most balanced choice overall.

The most important features (XGBoost) include deposit type, previous cancellations, required car parking spaces, market segment and customer type.

### ⚠️ Known limitations
- The dataset contains ~32,000 exact duplicate rows that are not removed, so identical bookings may appear in both the training and test sets. Scores are probably slightly optimistic.
- The `country` frequency encoding is computed on the full dataset before the split, which causes a minor leakage.
- The `number_of_bookings` feature relies on a `name` column that does not exist in this version of the dataset, so it is constant (always 1) and carries no information.

## 🛠️ Technologies Used
Python 3.10, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost and Jupyter.

## 🚀 How to Run
```bash
git clone https://github.com/billydassi101-ship-it/Hotel-Booking-Cancelation-Prediction.git
cd Hotel-Booking-Cancelation-Prediction

# (optional) create a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook hotel-booking-cancellation-prediction_5models.ipynb
```
The dataset `hotel_bookings.csv` is included in the repository and is read from the project folder. Run all cells from top to bottom. The grid searches can take a while (from several minutes to over an hour, depending on your machine).

## 📁 Repository Structure
```
Hotel-Booking-Cancelation-Prediction/
├── hotel-booking-cancellation-prediction_5models.ipynb   # Main notebook
├── hotel_bookings.csv                                    # Dataset
├── requirements.txt                                      # Python dependencies
├── .gitignore
└── README.md                                             # Project documentation
```

## 🙏 Acknowledgements
This project is **heavily inspired by the work of [Farzad Nekouee](https://github.com/FarzadNekouee)**. See his original [Hotel Booking Cancellation Prediction](https://github.com/FarzadNekouee/Hotel_Booking_Cancellation_Prediction) repository. The notebook's structure, explanatory text, visual style and the Decision Tree, Random Forest and XGBoost pipelines are largely based on his notebook.

Changes made in this version:
- Added two models: **Logistic Regression** (with feature scaling) and **Gradient Boosting**
- Frequency encoding of `country` instead of dropping it
- Updated 5-model comparison (results table and F1-score chart)

Dataset: N. Antonio, A. de Almeida, L. Nunes, *Hotel booking demand datasets*, Data in Brief, 22 (2019) 41–49.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome!

Made with ❤️ by Samuel DASSI
