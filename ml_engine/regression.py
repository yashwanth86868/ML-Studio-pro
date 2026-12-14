import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from ml_engine.preprocessing import create_preprocessor

def get_regression_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=150, random_state=42, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42)
    }

def train_regression_model(X, y, algorithm):
    if algorithm not in get_regression_models():
        raise ValueError("Unknown regression algorithm.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = Pipeline([("preprocessing", create_preprocessor(X_train)), ("model", get_regression_models()[algorithm])])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2 Score": r2_score(y_test, pred) if len(y_test) > 1 else float("nan")
    }
    return pipe, metrics, X_test, y_test, pred
