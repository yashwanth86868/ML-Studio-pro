import time
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from ml_engine.preprocessing import create_preprocessor

def get_classification_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=1),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=42)
    }

def build_classification_pipeline(X, model):
    return Pipeline([("preprocessing", create_preprocessor(X)), ("model", model)])

def train_classification_model(X, y, algorithm):
    if algorithm not in get_classification_models():
        raise ValueError("Unknown classification algorithm.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipe = build_classification_pipeline(X_train, get_classification_models()[algorithm])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_test, pred, average="weighted", zero_division=0)
    }
    return pipe, metrics, X_test, y_test, pred

def compare_classification_models(X, y):
    rows = []
    for name in get_classification_models():
        start = time.time()
        pipe, metrics, _, _, _ = train_classification_model(X, y, name)
        rows.append({"Algorithm": name, **metrics, "Training Time (seconds)": round(time.time()-start, 3)})
    return pd.DataFrame(rows).sort_values("F1 Score", ascending=False).reset_index(drop=True)
