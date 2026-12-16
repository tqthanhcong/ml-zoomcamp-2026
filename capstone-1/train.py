import pickle
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]
NUMERICAL = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = [
    "workclass", "education", "marital_status", "occupation",
    "relationship", "race", "sex", "native_country",
]
FEATURES = NUMERICAL + CATEGORICAL

DATA_PATH = Path("data/adult.csv")
MODEL_PATH = Path("model.bin")


def load_data(path: Path) -> pd.DataFrame:
    """Load and clean the UCI Adult Census Income dataset."""
    df = pd.read_csv(path, header=None, names=COLUMNS, skipinitialspace=True)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip().replace("?", "unknown")
    df = df.drop_duplicates().reset_index(drop=True)
    df["target"] = (df["income"] == ">50K").astype(int)
    return df.drop(columns=["income"])


def train() -> None:
    """Train the tuned XGBoost model on full_train and evaluate on test."""
    df = load_data(DATA_PATH)
    df_full_train, df_test = train_test_split(
        df, test_size=0.2, stratify=df["target"], random_state=42
    )

    y_full_train = df_full_train["target"].values
    y_test = df_test["target"].values

    dv = DictVectorizer(sparse=False)
    X_full_train = dv.fit_transform(df_full_train[FEATURES].to_dict(orient="records"))
    X_test = dv.transform(df_test[FEATURES].to_dict(orient="records"))

    model = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=7,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_full_train, y_full_train)

    y_pred = model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_pred)
    pr_auc = average_precision_score(y_test, y_pred)
    print(f"Test ROC-AUC: {roc_auc:.4f}")
    print(f"Test PR-AUC:  {pr_auc:.4f}")

    with MODEL_PATH.open("wb") as f_out:
        pickle.dump((dv, model), f_out)
    print(f"Saved model artifact to {MODEL_PATH}")


if __name__ == "__main__":
    train()
