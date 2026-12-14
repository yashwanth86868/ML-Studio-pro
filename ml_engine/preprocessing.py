import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

ID_NAMES = {"id", "loan_id", "user_id", "customer_id", "record_id"}

def clean_dataset(df):
    out = df.copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.drop_duplicates()
    out = out.dropna(axis=1, how="all")
    return out

def detect_feature_types(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()
    # Datetime values are deliberately excluded until explicit date feature engineering is configured.
    unsupported = [c for c in X.columns if c not in numeric and c not in categorical]
    if unsupported:
        raise ValueError(
            f"Unsupported feature types in columns {unsupported}. "
            "Convert datetime columns into numeric/categorical features or remove them."
        )
    return numeric, categorical

def create_preprocessor(X):
    X = X.copy().replace([np.inf, -np.inf], np.nan)
    numeric, categorical = detect_feature_types(X)
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    if not transformers:
        raise ValueError("No supported feature columns found.")
    return ColumnTransformer(transformers=transformers, remainder="drop")

def remove_identifier_columns(X):
    drop = [c for c in X.columns if str(c).strip().lower() in ID_NAMES]
    return X.drop(columns=drop), drop
