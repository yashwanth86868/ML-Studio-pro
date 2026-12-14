import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report
)
from ml_engine.preprocessing import create_preprocessor, remove_identifier_columns
from ml_engine.classification import get_classification_models
from ml_engine.regression import get_regression_models

def inspect_dataset(df):
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numerical_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist(),
        "unique_values": df.nunique(dropna=True).to_dict()
    }

def detect_ml_task(df, target_column):
    """Suggest a task; numeric targets default to regression, with UI override."""
    if target_column not in df.columns:
        raise ValueError("Target column does not exist.")
    target = df[target_column].dropna()
    if target.empty:
        raise ValueError("Target column has no usable values.")
    if (pd.api.types.is_object_dtype(target)
            or isinstance(target.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(target)
            or pd.api.types.is_string_dtype(target)):
        return "Classification"
    name = str(target_column).strip().lower().replace("_", " ").replace("-", " ")
    class_hints = ("class", "label", "status", "churn", "outcome", "target",
                   "category", "segment", "approved", "attrition", "survived")
    if any(hint in name for hint in class_hints):
        return "Classification"
    # Numeric targets such as salary, price, sales and marks are continuous by default.
    return "Regression"

def prepare_supervised_data(df, target_column, task):
    if target_column not in df.columns:
        raise ValueError("Target column not found.")
    data = df.dropna(subset=[target_column]).copy()
    X = data.drop(columns=[target_column])
    y = data[target_column]
    X, removed_ids = remove_identifier_columns(X)
    if X.empty:
        raise ValueError("No usable feature columns remain after removing identifier columns.")
    if task == "Classification":
        if y.nunique() < 2:
            raise ValueError("Classification requires at least two target classes.")
    elif task == "Regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        if y.nunique() < 2:
            raise ValueError("Regression requires at least two distinct numeric target values.")
    else:
        raise ValueError("Task must be Classification or Regression.")
    if len(X) < 10:
        raise ValueError("At least 10 usable rows are recommended.")
    return X, y

def _cv_classification(X_train, y_train):
    min_count = int(y_train.value_counts().min())
    n_splits = min(5, min_count)
    if n_splits < 2:
        raise ValueError("Each class needs at least two training rows for cross-validation.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {"accuracy": "accuracy", "precision": "precision_weighted",
               "recall": "recall_weighted", "f1": "f1_weighted"}
    rows = []
    for name, model in get_classification_models().items():
        pipe = Pipeline([("preprocessing", create_preprocessor(X_train)), ("model", model)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        rows.append({
            "Algorithm": name,
            "Mean Accuracy": scores["test_accuracy"].mean(),
            "Mean Precision": scores["test_precision"].mean(),
            "Mean Recall": scores["test_recall"].mean(),
            "Mean F1 Score": scores["test_f1"].mean(),
            "F1 Std Dev": scores["test_f1"].std()
        })
    return pd.DataFrame(rows).sort_values("Mean F1 Score", ascending=False).reset_index(drop=True)

def _cv_regression(X_train, y_train):
    # Keep at least two validation rows per fold so R² is defined.
    n_splits = min(5, len(X_train) // 2)
    if n_splits < 2:
        raise ValueError("At least four training rows are needed for regression cross-validation.")
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    rows = []
    for name, model in get_regression_models().items():
        pipe = Pipeline([("preprocessing", create_preprocessor(X_train)), ("model", model)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        rows.append({
            "Algorithm": name,
            "Mean MAE": -scores["test_mae"].mean(),
            "Mean RMSE": -scores["test_rmse"].mean(),
            "Mean R2 Score": scores["test_r2"].mean()
        })
    return pd.DataFrame(rows).sort_values("Mean RMSE", ascending=True).reset_index(drop=True)

def run_classification_automl(X, y, test_size=0.2):
    if y.value_counts().min() < 2:
        raise ValueError("Each class needs at least two rows for a stratified split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    cv_results = _cv_classification(X_train, y_train)
    best_name = cv_results.iloc[0]["Algorithm"]
    model = get_classification_models()[best_name]
    test_pipeline = Pipeline([("preprocessing", create_preprocessor(X_train)), ("model", model)])
    test_pipeline.fit(X_train, y_train)
    pred = test_pipeline.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_test, pred, average="weighted", zero_division=0)
    }
    return {
        "problem_type": "Classification", "best_model_name": best_name,
        "cv_results": cv_results, "test_metrics": metrics,
        "test_pipeline": test_pipeline, "X_test": X_test,
        "y_test": y_test, "test_predictions": pred,
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0)
    }

def run_regression_automl(X, y, test_size=0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    cv_results = _cv_regression(X_train, y_train)
    best_name = cv_results.iloc[0]["Algorithm"]
    model = get_regression_models()[best_name]
    test_pipeline = Pipeline([("preprocessing", create_preprocessor(X_train)), ("model", model)])
    test_pipeline.fit(X_train, y_train)
    pred = test_pipeline.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2 Score": r2_score(y_test, pred) if len(y_test) > 1 else float("nan")
    }
    return {
        "problem_type": "Regression", "best_model_name": best_name,
        "cv_results": cv_results, "test_metrics": metrics,
        "test_pipeline": test_pipeline, "X_test": X_test,
        "y_test": y_test, "test_predictions": pred
    }

def save_final_model(X, y, target_column, task, result, model_path):
    model_map = get_classification_models() if task == "Classification" else get_regression_models()
    best_name = result["best_model_name"]
    final_pipeline = Pipeline([
        ("preprocessing", create_preprocessor(X)),
        ("model", model_map[best_name])
    ])
    final_pipeline.fit(X, y)
    bundle = {
        "pipeline": final_pipeline,
        "model_name": best_name,
        "target_column": target_column,
        "feature_columns": X.columns.tolist(),
        "problem_type": task,
        "cv_results": result["cv_results"].to_dict(orient="records"),
        "test_metrics": result["test_metrics"],
        "validation_metric": "Mean F1 Score" if task == "Classification" else "Mean RMSE",
        "validation_score": float(result["cv_results"].iloc[0]["Mean F1 Score" if task == "Classification" else "Mean RMSE"]),
        "test_size": len(result["X_test"]) / len(X)
    }
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(bundle, model_path)
    result["model_path"] = model_path
    return model_path
