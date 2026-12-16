# Adult Census Income Prediction

Machine Learning Zoomcamp 2026 — **Capstone 1**  
**Author:** Cong Tran (`tqthanhcong`)

---

## 1. Problem Description

Estimating whether an individual's annual income exceeds **\$50,000** based on demographic, educational, and employment attributes is a core tabular classification task for socioeconomic modeling, financial product eligibility, and credit-capacity pre-screening.

**Objective:**  
Train, tune, containerize, and deploy a binary classification REST API that predicts `income >50K` (`True` / `False`) and its probability (`high_income_probability`) using the **UCI Adult Census Income Dataset** (`32,561` raw records, `32,537` deduplicated records).

---

## 2. Dataset & Reproducibility

- **Source:** [UCI Machine Learning Repository — Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult)
- **Committed data:** `data/adult.csv` is included directly in this repository for one-command reproducibility.
- **Download manually (optional):**
  ```bash
  curl -sL "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data" -o data/adult.csv
  ```

---

## 3. Exploratory Data Analysis & Model Comparison

In [`notebook.ipynb`](notebook.ipynb):
- **Data cleaning:** Assigned column headers, stripped whitespace, mapped `'?'` to `'unknown'`, removed 24 exact duplicate rows (`32,537` remaining).
- **Target balance:** `<=50K` (`75.91%`), `>50K` (`24.09%`).
- **Feature analysis:** Computed Mutual Information for categorical features (`relationship`, `marital_status`, `education`, `occupation` ranked highest) and Pearson correlation for numerical features (`education_num`, `age`, `hours_per_week`, `capital_gain` ranked highest).
- **Model selection (stratified 60/20/20 split):**

| Model | Best Tuned Hyperparameters | Validation ROC-AUC |
|---|---|---:|
| **XGBoost** | `learning_rate=0.05`, `max_depth=7`, `min_child_weight=1` | **0.9254** |
| Random Forest | `n_estimators=150`, `max_depth=16`, `min_samples_leaf=3` | 0.9133 |
| Decision Tree | `max_depth=8`, `min_samples_leaf=20` | 0.9012 |
| Logistic Regression | `C=10.0` | 0.8850 |

- **Final Test Set Evaluation (XGBoost trained on `full_train`):**
  - **Test ROC-AUC:** `0.9341`
  - **Test PR-AUC:** `0.8446`

---

## 4. Project Structure

```text
capstone-1/
├── data/
│   └── adult.csv               # UCI Adult Census Income dataset
├── deployment/
│   ├── deployment.yaml         # Kubernetes Deployment (2 replicas + probes)
│   └── service.yaml            # Kubernetes LoadBalancer Service
├── .dockerignore
├── Dockerfile                  # Container image definition
├── README.md
├── model.bin                   # Trained DictVectorizer + XGBoost artifact
├── notebook.ipynb              # Executed EDA, tuning & evaluation notebook
├── predict.py                  # FastAPI prediction service
├── render.yaml                 # Render cloud deployment blueprint
├── requirements.txt            # Pinned Python dependencies
├── test_predict.py             # End-to-end API verification script
└── train.py                    # Standalone training & export script
```

---

## 5. Environment Setup

Create and activate a Python virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 6. Training & Running Locally

1. **Train the model and generate `model.bin`:**
   ```bash
   python train.py
   ```

2. **Start the FastAPI server:**
   ```bash
   uvicorn predict:app --host 0.0.0.0 --port 9696
   ```

3. **Test the `/health` and `/predict` endpoints:**
   ```bash
   python test_predict.py
   ```
   Observed test output:
   ```text
   Health: 200 {'status': 'ok'}
   high_profile: 200 {'high_income_probability': 0.9816, 'high_income': True}
   low_profile: 200 {'high_income_probability': 0.0012, 'high_income': False}
   ```

---

## 7. Containerization (Docker)

Build and run the containerized prediction service:

```bash
docker build -t adult-income-predictor:latest .
docker run --rm -p 9696:9696 adult-income-predictor:latest
```

Verify with:
```bash
python test_predict.py
```

---

## 8. Cloud & Kubernetes Deployment

- **Kubernetes:** Apply the manifests in `deployment/`:
  ```bash
  kubectl apply -f deployment/deployment.yaml
  kubectl apply -f deployment/service.yaml
  kubectl get svc adult-income-predictor-svc
  ```
- **Cloud (Render):** [`render.yaml`](render.yaml) defines a Docker web service with `/health` check on port `9696`. Deploy by connecting the repository in Render and selecting the `capstone-1` directory, then run:
  ```bash
  API_URL=https://<your-deployed-url> python test_predict.py
  ```
