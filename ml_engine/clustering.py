import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score

def _cluster_pipeline():
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])

def train_clustering_model(X, n_clusters=3):
    if X.shape[1] < 2 or len(X) <= n_clusters:
        raise ValueError("Need at least two features and more rows than clusters.")
    pipe = _cluster_pipeline()
    transformed = pipe.fit_transform(X)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(transformed)
    score = silhouette_score(transformed, labels) if len(set(labels)) > 1 else float("nan")
    return {"preprocessor": pipe, "model": model}, {"Silhouette Score": score, "Inertia": model.inertia_}, labels

def calculate_elbow_method(X, max_clusters=10):
    transformed = _cluster_pipeline().fit_transform(X)
    upper = min(max_clusters, len(X)-1)
    if upper < 2:
        raise ValueError("Not enough rows for elbow analysis.")
    ks, inertias = [], []
    for k in range(2, upper+1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(transformed)
        ks.append(k)
        inertias.append(model.inertia_)
    return ks, inertias
