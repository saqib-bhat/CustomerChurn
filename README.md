# 📉 Customer Churn Prediction System

An end-to-end machine learning project that predicts whether a telecom customer is likely to **churn** (leave) or **stay**. It covers the full ML lifecycle: exploratory data analysis, preprocessing, model training with **MLflow** experiment tracking, a **FastAPI** prediction service, a **Streamlit** web UI, and **Docker** deployment on **Render**.

---

## ✨ Features

- **EDA notebook** – data cleaning and visual analysis of the IBM Telco Customer Churn dataset
- **Preprocessing pipeline** – `StandardScaler` for numeric features and `OneHotEncoder` for categorical features, combined in a scikit-learn `ColumnTransformer`
- **Random Forest classifier** – tuned hyperparameters, stratified 80/20 train/test split
- **Experiment tracking** – parameters, metrics and model artifacts logged to MLflow
- **REST API** – FastAPI service with request validation (Pydantic) and interactive Swagger docs
- **Readable predictions** – churn probability, a High/Medium/Low confidence level and a business-friendly message
- **Prediction logging** – every prediction is saved to `prediction_logs/prediction_history.csv`
- **Application logging** – console and file logs in `logs/project.log`
- **Streamlit UI** – a form for entering customer details and viewing the prediction
- **Dockerized** – separate images for the API and the UI, ready for Render

---

## 📊 Model Performance

Random Forest results on the held-out test set (20%, stratified), as logged in MLflow:

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.7984 |
| Precision | 0.6552 |
| Recall    | 0.5080 |
| F1 Score  | 0.5723 |
| ROC AUC   | 0.8388 |

**Hyperparameters** (`src/utils/config.py`):

```python
n_estimators=300, max_depth=12, min_samples_split=5,
min_samples_leaf=2, random_state=42
```

---

## 🛠️ Tech Stack

| Area              | Tools                                   |
|-------------------|-----------------------------------------|
| Language          | Python 3.11                             |
| Data & ML         | pandas, NumPy, scikit-learn, SciPy, joblib |
| Visualization     | Matplotlib, Seaborn                     |
| Experiment tracking | MLflow                                |
| API               | FastAPI, Uvicorn, Pydantic              |
| Frontend          | Streamlit                               |
| Deployment        | Docker, Render                          |

---

## 📁 Project Structure

```
CustomerChurn/
├── artifacts/
│   ├── model.pkl                # Trained Random Forest model
│   └── preprocessor.pkl         # Fitted ColumnTransformer
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
│       └── cleaned_data.csv     # Output of the EDA notebook
├── notebooks/
│   └── eda.ipynb                # EDA + data cleaning
├── prediction_logs/
│   └── prediction_history.csv   # Log of API predictions
├── src/
│   ├── api/
│   │   ├── app.py               # FastAPI app and routes
│   │   ├── predictor.py         # Loads artifacts, runs predictions
│   │   └── schemas.py           # Pydantic request schema
│   ├── data/
│   │   └── preprocess.py        # Feature engineering & train/test split
│   ├── models/
│   │   └── train_model.py       # Training + MLflow logging
│   └── utils/
│       ├── config.py            # Paths, versions, hyperparameters
│       └── logger.py            # Logging setup
├── streamlit_app.py             # Streamlit frontend
├── Dockerfile                   # API image
├── Dockerfile.streamlit         # UI image
├── mlflow.db                    # MLflow tracking database (SQLite)
└── requirements.txt
```

---

## 📦 Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) – 7,043 customers with 19 features and a `Churn` (Yes/No) target.

| Group        | Features |
|--------------|----------|
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Services     | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Account      | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |

**Cleaning (in `notebooks/eda.ipynb`):** `TotalCharges` is converted to numeric, and its missing values are filled with the median. The result is saved to `data/processed/cleaned_data.csv`.

---

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/saqib-bhat/CustomerChurn.git
cd CustomerChurn

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. (Optional) Re-create the cleaned data

Run `notebooks/eda.ipynb` from inside the `notebooks/` folder. It writes `data/processed/cleaned_data.csv`. A cleaned copy is already included in the repo.

### 3. Train the model

Run from the project root:

```bash
python -m src.models.train_model
```

This prints the metrics, classification report and confusion matrix. It saves `artifacts/model.pkl` and `artifacts/preprocessor.pkl` and logs the run to MLflow.

> **Note:** On a fresh clone without an `artifacts/` folder, training fails. See [Known Issues](#️-known-issues--roadmap).

### 4. View experiments in MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000.

### 5. Start the API

```bash
uvicorn src.api.app:app --reload
```

- API: http://127.0.0.1:8000
- Swagger docs: http://127.0.0.1:8000/docs

### 6. Start the Streamlit UI

```bash
streamlit run streamlit_app.py
```

> The UI points to the deployed backend by default. To use your local API, set `API_BASE_URL` in `streamlit_app.py` to `http://127.0.0.1:8000`.

---

## 📡 API Reference

| Method | Endpoint   | Description                     |
|--------|------------|---------------------------------|
| GET    | `/`        | Service status, name and version |
| GET    | `/health`  | Health check                    |
| POST   | `/predict` | Predict churn for one customer  |

### Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 190.0
  }'
```

### Example response

```json
{
  "prediction": 1,
  "prediction_label": "Churn",
  "churn_probability": 0.8123,
  "confidence": "High",
  "message": "This customer is likely to churn. Consider offering a retention plan or discount.",
  "model": "Random Forest Classifier",
  "api_version": "1.0.0"
}
```

The response values above are illustrative.

**Confidence levels:** for the predicted class, a probability of 0.80 or more is **High**, 0.60–0.79 is **Medium**, and below 0.60 is **Low**.

---

## 🐳 Docker

**API**

```bash
docker build -t churn-api -f Dockerfile .
docker run -p 10000:10000 churn-api
```

**Streamlit UI**

```bash
docker build -t churn-ui -f Dockerfile.streamlit .
docker run -p 8501:10000 churn-ui
```

Both images read the `PORT` environment variable (default `10000`), which Render sets automatically.

---

## ⚙️ Configuration

These values can be overridden with environment variables or a `.env` file:

| Variable            | Default                          |
|---------------------|----------------------------------|
| `MODEL_PATH`        | `artifacts/model.pkl`            |
| `PREPROCESSOR_PATH` | `artifacts/preprocessor.pkl`     |
| `API_VERSION`       | `1.0.0`                          |
| `PROJECT_NAME`      | `Customer Churn Prediction API`  |

---

## ⚠️ Known Issues / Roadmap

- [ ] **Training fails on a fresh clone.** `train_model.py` calls `mlflow.log_artifact(MODEL_PATH)` before `joblib.dump(...)` saves the model. Move the two `log_artifact` calls after the dumps.
- [ ] **Low recall on churners (0.51).** Try `class_weight="balanced"`, SMOTE or threshold tuning, and compare with XGBoost or LightGBM.
- [ ] **Loose input validation.** The schema accepts any string. Use `Literal[...]` types for the categorical fields.
- [ ] **Hard-coded backend URL** in `streamlit_app.py`. Read it from an environment variable instead.
- [ ] **Data cleaning lives only in the notebook.** Move it into `src/data/` so the pipeline can run end to end from scripts.
- [ ] `artifacts/` is listed in `.gitignore` but is committed. Decide whether to track it.
- [ ] Add unit tests for the API and preprocessing.
- [ ] Add a feature-importance / SHAP explanation for each prediction.

---

## 👤 Author

**Saqib Bhat** – [@saqib-bhat](https://github.com/saqib-bhat)

---

## 📄 License

This project does not include a license file yet. Add one (for example MIT) if you want others to use it.
