# 🛡️ Customer Churn Prediction

> End-to-end ML pipeline to predict customer churn using **Scikit-learn**, **XGBoost**, **Pandas**, and **NumPy** — with an interactive **Streamlit** dashboard.

---

## 📁 Project Structure

```
churn_prediction/
│
├── utils/
│   ├── __init__.py          # Package exports
│   ├── data_generator.py    # Synthetic telecom dataset generator
│   ├── preprocessing.py     # Cleaning, feature engineering, encoding, scaling
│   └── models.py            # Model definitions, training, evaluation, persistence
│
├── streamlit_app/
│   └── app.py               # Interactive Streamlit dashboard (4 pages)
│
├── notebooks/
│   └── churn_eda.ipynb      # EDA + training walkthrough
│
├── data/                    # Auto-generated CSV saved here
├── models/                  # Saved .joblib model files
├── outputs/                 # Predictions, comparison CSVs
│
├── train.py                 # End-to-end training pipeline (CLI)
├── predict.py               # Inference for new customers (CLI)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

```bash
cd churn_prediction
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Train All Models

```bash
python train.py                          # uses synthetic data (auto-generated)
python train.py --csv data/your_data.csv # use your own CSV
```

Trains 4 models, prints a comparison table, and saves `.joblib` files to `models/`.

### 2. Streamlit Dashboard

```bash
streamlit run streamlit_app/app.py
```

Opens at **http://localhost:8501** with 4 pages:
- **Overview** — churn rate, distributions, key charts
- **Model Comparison** — radar chart, ROC curves, confusion matrix, feature importance
- **Predict Customer** — interactive sliders → churn probability gauge
- **Data Explorer** — filterable table, correlation heatmap

### 3. Predict via CLI

```bash
# Interactive mode
python predict.py --interactive

# Batch mode
python predict.py --csv data/new_customers.csv --model xgboost
```

### 4. Jupyter Notebook

```bash
cd notebooks
jupyter notebook churn_eda.ipynb
```

---

## 🧠 ML Pipeline

```
Raw CSV Data
     │
     ▼
Data Cleaning
  • Drop ID cols    • Coerce numerics
  • Drop null rows  • Fill missing categoricals
     │
     ▼
Feature Engineering
  • tenure_group          (binned tenure)
  • charge_group          (binned monthly charge)
  • avg_monthly_spend     (total / tenure)
  • num_services          (count of active services)
  • is_month_to_month     (binary flag)
  • uses_e_check          (binary flag)
  • has_fiber             (binary flag)
     │
     ▼
Encoding
  • Yes/No → 0/1
  • Gender → 0/1
  • Multi-category → One-Hot (drop_first)
     │
     ▼
Train/Test Split (80/20, stratified)
     │
     ▼
StandardScaler (fit on train only)
     │
     ▼
Model Training
  ┌──────────────────────────────────┐
  │ Logistic Regression (baseline)   │
  │ Random Forest (200 trees)        │
  │ XGBoost (scale_pos_weight=3)     │
  │ Gradient Boosting                │
  └──────────────────────────────────┘
     │
     ▼
Evaluation
  • Accuracy  • Precision  • Recall
  • F1 Score  • ROC AUC   • PR AUC
  • Confusion Matrix  • Classification Report
```

---

## 📊 Metrics Explained

| Metric     | Why it matters for churn                          |
|------------|---------------------------------------------------|
| ROC AUC    | Overall discrimination power                      |
| Recall     | Catch as many churners as possible                |
| Precision  | Avoid wasting retention budget on non-churners    |
| F1 Score   | Balance between precision and recall              |

---

## 🛠️ Tech Stack

| Layer            | Technology                              |
|------------------|-----------------------------------------|
| Data             | Pandas, NumPy                           |
| Preprocessing    | Scikit-learn (LabelEncoder, Scaler)     |
| Models           | Logistic Regression, Random Forest, Gradient Boosting (sklearn), XGBoost |
| Evaluation       | sklearn.metrics                         |
| Dashboard        | Streamlit, Plotly                       |
| Persistence      | joblib                                  |
| Notebook         | Jupyter, Matplotlib, Seaborn            |

---

## 📈 Expected Results (Synthetic Data)

| Model               | ROC AUC | F1 Score |
|---------------------|---------|----------|
| XGBoost             | ~0.88   | ~0.72    |
| Gradient Boosting   | ~0.87   | ~0.71    |
| Random Forest       | ~0.85   | ~0.70    |
| Logistic Regression | ~0.80   | ~0.65    |
