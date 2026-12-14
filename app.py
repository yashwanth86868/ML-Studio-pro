import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.inspection import permutation_importance

from ml_engine.data_loader import load_dataset
from ml_engine.preprocessing import clean_dataset
from ml_engine.eda import (
    generate_histogram, generate_correlation_heatmap,
    generate_boxplot, generate_scatterplot
)
from ml_engine.classification import (
    get_classification_models, train_classification_model
)
from ml_engine.regression import (
    get_regression_models, train_regression_model
)
from ml_engine.clustering import (
    train_clustering_model, calculate_elbow_method
)
from ml_engine.automl import (
    inspect_dataset, detect_ml_task, prepare_supervised_data,
    run_classification_automl, run_regression_automl,
    save_final_model
)

st.set_page_config(page_title="ML Studio Pro", page_icon="🤖", layout="wide")
st.title("🤖 ML Studio Pro")
st.caption("Intelligent AutoML & Machine Learning Platform")

CLASSIFICATION_MODEL_PATH = "models/best_classification_model.pkl"
REGRESSION_MODEL_PATH = "models/best_regression_model.pkl"


def read_upload(uploaded):
    if uploaded is None:
        return None
    return load_dataset(uploaded)


def get_model_paths():
    return [p for p in [CLASSIFICATION_MODEL_PATH, REGRESSION_MODEL_PATH] if os.path.exists(p)]


menu = st.sidebar.selectbox(
    "Navigation",
    ["Home", "Dataset Manager", "Data Analysis", "Preprocessing",
     "Model Training", "Clustering", "AutoML", "Prediction Engine",
     "Model Evaluation", "Explainable AI"]
)

if menu == "Home":
    st.header("Welcome to ML Studio Pro")
    st.success("Application is ready.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Classification algorithms", len(get_classification_models()))
    c2.metric("Regression algorithms", len(get_regression_models()))
    c3.metric("Saved models", len(get_model_paths()))
    st.markdown("""
    **Capabilities**
    - CSV and Excel upload
    - Dataset inspection and exploratory analysis
    - Missing-value handling, scaling and categorical encoding
    - Classification, regression and clustering
    - Cross-validated AutoML with an independent holdout test
    - Saved model bundles, batch prediction and permutation importance
    """)

elif menu == "Dataset Manager":
    st.header("📂 Dataset Manager")
    upload = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"], key="dataset_manager")
    if upload:
        try:
            df = read_upload(upload)
            st.session_state["dataset"] = df
            st.success(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
        except Exception as e:
            st.error(f"Could not load dataset: {e}")
    df = st.session_state.get("dataset")
    if df is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", len(df))
        c2.metric("Columns", len(df.columns))
        c3.metric("Missing cells", int(df.isna().sum().sum()))
        st.dataframe(df.head(30), use_container_width=True)
        info = pd.DataFrame({
            "Column": df.columns.astype(str),
            "Type": df.dtypes.astype(str).values,
            "Missing": df.isna().sum().values,
            "Unique": df.nunique(dropna=True).values
        })
        st.subheader("Column profile")
        st.dataframe(info, use_container_width=True)
        st.subheader("Statistical summary")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

elif menu == "Data Analysis":
    st.header("📊 Exploratory Data Analysis")
    df = st.session_state.get("dataset")
    if df is None:
        st.info("Upload a dataset in Dataset Manager first.")
    else:
        nums = df.select_dtypes(include="number").columns.tolist()
        if nums:
            col = st.selectbox("Numerical column", nums)
            st.pyplot(generate_histogram(df, col), use_container_width=True)
            st.pyplot(generate_boxplot(df, col), use_container_width=True)
            if len(nums) > 1:
                st.pyplot(generate_correlation_heatmap(df), use_container_width=True)
                a, b = st.columns(2)
                xcol = a.selectbox("X axis", nums, key="eda_x")
                ycol = b.selectbox("Y axis", nums, index=min(1, len(nums)-1), key="eda_y")
                st.pyplot(generate_scatterplot(df, xcol, ycol), use_container_width=True)
        else:
            st.info("No numerical columns found.")

elif menu == "Preprocessing":
    st.header("⚙️ Data Preprocessing")
    df = st.session_state.get("dataset")
    if df is None:
        st.info("Upload a dataset first.")
    else:
        st.write("Original dataset", df.shape)
        st.dataframe(df.head(20), use_container_width=True)
        if st.button("Clean duplicates, infinities and empty columns"):
            cleaned = clean_dataset(df)
            st.session_state["cleaned_dataset"] = cleaned
            st.success(f"Cleaned dataset: {cleaned.shape[0]} rows × {cleaned.shape[1]} columns")
        if "cleaned_dataset" in st.session_state:
            st.dataframe(st.session_state["cleaned_dataset"].head(20), use_container_width=True)

elif menu == "Model Training":
    st.header("🤖 Manual Model Training")
    df = st.session_state.get("cleaned_dataset", st.session_state.get("dataset"))
    if df is None:
        st.info("Upload a dataset first.")
    else:
        target = st.selectbox("Target column", df.columns, key="manual_target")
        task_guess = detect_ml_task(df, target)
        task = st.radio("Task", ["Classification", "Regression"],
                        index=0 if task_guess == "Classification" else 1,
                        horizontal=True, key="manual_task")
        try:
            X, y = prepare_supervised_data(df, target, task)
            if task == "Classification":
                algo = st.selectbox("Algorithm", list(get_classification_models()))
                if st.button("Train classification model"):
                    model, metrics, X_test, y_test, pred = train_classification_model(X, y, algo)
                    st.session_state["manual_model"] = model
                    st.json(metrics)
                    fig, ax = plt.subplots()
                    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax)
                    st.pyplot(fig)
            else:
                algo = st.selectbox("Algorithm", list(get_regression_models()))
                if st.button("Train regression model"):
                    model, metrics, X_test, y_test, pred = train_regression_model(X, y, algo)
                    st.session_state["manual_model"] = model
                    st.json(metrics)
        except Exception as e:
            st.error(str(e))

elif menu == "Clustering":
    st.header("🔍 Clustering")
    df = st.session_state.get("cleaned_dataset", st.session_state.get("dataset"))
    if df is None:
        st.info("Upload a dataset first.")
    else:
        cols = df.select_dtypes(include="number").columns.tolist()
        chosen = st.multiselect("Select numerical features", cols, default=cols[:min(3, len(cols))])
        if len(chosen) >= 2 and len(df) >= 4:
            k = st.slider("Number of clusters", 2, min(10, len(df)-1), min(3, len(df)-1))
            if st.button("Run K-Means"):
                try:
                    model, metrics, labels = train_clustering_model(df[chosen], k)
                    result = df[chosen].copy()
                    result["Cluster"] = labels
                    st.session_state["cluster_model"] = model
                    st.json(metrics)
                    st.dataframe(result, use_container_width=True)
                except Exception as e:
                    st.error(str(e))
            if st.button("Generate elbow curve"):
                try:
                    ks, inertias = calculate_elbow_method(df[chosen], min(10, len(df)-1))
                    fig, ax = plt.subplots()
                    ax.plot(ks, inertias, marker="o")
                    ax.set_xlabel("Number of clusters")
                    ax.set_ylabel("Inertia")
                    ax.set_title("Elbow method")
                    st.pyplot(fig)
                except Exception as e:
                    st.error(str(e))
        else:
            st.info("Select at least two numerical features and provide at least four rows.")

elif menu == "AutoML":
    st.header("⚡ Universal AutoML")
    st.write("Compare algorithms using cross-validation, evaluate the selected model on an independent holdout set, then save a final model.")
    upload = st.file_uploader("Upload CSV or Excel dataset", type=["csv", "xlsx"], key="automl_file")
    if upload:
        try:
            st.session_state["automl_df"] = read_upload(upload)
        except Exception as e:
            st.error(f"Upload failed: {e}")
    df = st.session_state.get("automl_df")
    if df is not None:
        report = inspect_dataset(df)
        if report["rows"] < 30:
            st.error("Very small dataset: fewer than 30 rows. AutoML may run, but test metrics will be highly unstable and should not be treated as reliable.")
        elif report["rows"] < 100:
            st.warning("Small dataset: fewer than 100 rows. Collect more representative data before relying on predictions.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", report["rows"])
        c2.metric("Columns", report["columns"])
        c3.metric("Duplicate rows", report["duplicate_rows"])
        st.write("Missing values by column", report["missing_values"])
        st.dataframe(df.head(15), use_container_width=True)
        target = st.selectbox("Select target column", df.columns, key="automl_target")
        suggested = detect_ml_task(df, target)
        st.info(f"Suggested task: {suggested}. Please verify it. Numeric targets default to Regression; use the manual selector for numeric-coded class labels.")
        task = st.radio("Confirm task", ["Classification", "Regression"],
                        index=0 if suggested == "Classification" else 1,
                        horizontal=True, key="automl_task")
        test_size = st.slider("Independent test size", 0.10, 0.40, 0.20, 0.05)
        if st.button("🚀 Run AutoML", type="primary"):
            for key in ["automl_result", "automl_bundle_path"]:
                st.session_state.pop(key, None)
            try:
                X, y = prepare_supervised_data(df, target, task)
                with st.spinner("Comparing and validating models..."):
                    if task == "Classification":
                        result = run_classification_automl(X, y, test_size=test_size)
                    else:
                        result = run_regression_automl(X, y, test_size=test_size)
                    model_path = save_final_model(
                        X, y, target, task, result,
                        CLASSIFICATION_MODEL_PATH if task == "Classification" else REGRESSION_MODEL_PATH
                    )
                    result["model_path"] = model_path
                    st.session_state["automl_result"] = result
                    st.session_state["automl_bundle_path"] = model_path
                st.success("AutoML completed. The winning model was evaluated on the untouched holdout set and the deployment pipeline was fitted on all labelled rows.")
            except Exception as e:
                st.error(f"AutoML failed: {e}")
        result = st.session_state.get("automl_result")
        if result:
            st.subheader("Cross-validation comparison (training partition only)")
            st.dataframe(result["cv_results"], use_container_width=True)
            st.subheader("Independent holdout test performance")
            st.metric("Selected algorithm", result["best_model_name"])
            if task == "Classification":
                m = result["test_metrics"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{m['Accuracy']:.2%}")
                c2.metric("Precision", f"{m['Precision']:.2%}")
                c3.metric("Recall", f"{m['Recall']:.2%}")
                c4.metric("F1", f"{m['F1 Score']:.2%}")
                fig, ax = plt.subplots()
                ConfusionMatrixDisplay.from_predictions(result["y_test"], result["test_predictions"], ax=ax)
                st.pyplot(fig)
                st.dataframe(pd.DataFrame(result["classification_report"]).T, use_container_width=True)
            else:
                m = result["test_metrics"]
                c1, c2, c3 = st.columns(3)
               # Safely retrieve regression metrics
                mae = m.get("MAE", m.get("mae"))
                rmse = m.get("RMSE", m.get("rmse"))
                r2 = m.get("R2 Score", m.get("R2", m.get("r2")))

                c1.metric("MAE", f"{mae:.4f}" if mae is not None else "Unavailable")
                c2.metric("RMSE", f"{rmse:.4f}" if rmse is not None else "Unavailable")
                c3.metric(
    "R²",
    f"{r2:.4f}" if r2 is not None and np.isfinite(r2) else "Unavailable"
)
                st.write("DEBUG - Test metrics:", m)
                actual = pd.Series(result["y_test"]).reset_index(drop=True)
                predicted = pd.Series(result["test_predictions"])
                result_df = pd.DataFrame({"Actual": actual, "Predicted": predicted})
                result_df["Absolute Error"] = (result_df["Actual"] - result_df["Predicted"]).abs()
                result_df["Percentage Error (%)"] = np.where(
                    result_df["Actual"].abs() > 1e-12,
                    result_df["Absolute Error"] / result_df["Actual"].abs() * 100,
                    np.nan
                )
                st.subheader("Actual vs Predicted Analysis")
                st.dataframe(result_df.round(4), use_container_width=True)
                st.download_button("Download actual vs predicted CSV", result_df.to_csv(index=False).encode("utf-8"), "actual_vs_predicted.csv", "text/csv")
                fig, ax = plt.subplots()
                ax.scatter(result_df["Actual"], result_df["Predicted"])
                low = min(result_df["Actual"].min(), result_df["Predicted"].min())
                high = max(result_df["Actual"].max(), result_df["Predicted"].max())
                ax.plot([low, high], [low, high], linestyle="--")
                ax.set_xlabel("Actual")
                ax.set_ylabel("Predicted")
                ax.set_title("Actual vs Predicted (independent holdout)")
                st.pyplot(fig, use_container_width=True)
                fig, ax = plt.subplots()
                ax.scatter(result_df["Predicted"], result_df["Actual"] - result_df["Predicted"])
                ax.axhline(0, linestyle="--")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Residual (actual - predicted)")
                ax.set_title("Residual analysis (independent holdout)")
                st.pyplot(fig, use_container_width=True)
                if len(result_df) < 10:
                    st.warning("The holdout contains fewer than 10 rows. Metrics and plots are too small-sample-sensitive for a dependable performance conclusion.")
                if np.isfinite(m["R2 Score"]) and m["R2 Score"] < 0:
                    st.warning("The holdout R² is negative: this model performed worse than predicting the test-set mean.")
            st.success(f"Saved model: {result['model_path']}")
            with open(result["model_path"], "rb") as f:
                st.download_button("Download trained model bundle", f, file_name=os.path.basename(result["model_path"]))

elif menu == "Prediction Engine":
    st.header("🔮 Prediction Engine")
    paths = get_model_paths()
    if not paths:
        st.info("Run AutoML first to create a saved model.")
    else:
        path = st.selectbox("Select saved model", paths)
        try:
            bundle = joblib.load(path)
            st.success(f"{bundle['problem_type']} — {bundle['model_name']}")
            st.write("Target:", bundle["target_column"])
            st.write("Expected features:", bundle["feature_columns"])
            upload = st.file_uploader("Upload new feature data (CSV/XLSX)", type=["csv", "xlsx"], key="predict_file")
            if upload:
                new_df = read_upload(upload)
                missing = [c for c in bundle["feature_columns"] if c not in new_df.columns]
                if missing:
                    st.error(f"Missing required columns: {missing}")
                else:
                    X_new = new_df[bundle["feature_columns"]].copy()
                    pred = bundle["pipeline"].predict(X_new)
                    output = new_df.copy()
                    output[f"Predicted {bundle['target_column']}"] = pred
                    if bundle["problem_type"] == "Classification" and hasattr(bundle["pipeline"], "predict_proba"):
                        probs = bundle["pipeline"].predict_proba(X_new)
                        classes = bundle["pipeline"].named_steps["model"].classes_
                        for i, cls in enumerate(classes):
                            output[f"Probability {cls} (%)"] = np.round(probs[:, i] * 100, 2)
                        output["Prediction Confidence (%)"] = np.round(probs.max(axis=1) * 100, 2)
                    st.dataframe(output, use_container_width=True)
                    st.download_button("Download predictions CSV", output.to_csv(index=False).encode(), "predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not use model: {e}")

elif menu == "Model Evaluation":
    st.header("📈 Model Evaluation")
    paths = get_model_paths()
    if not paths:
        st.info("Run AutoML first.")
    else:
        path = st.selectbox("Saved model", paths, key="eval_model")
        bundle = joblib.load(path)
        st.write("Algorithm:", bundle["model_name"])
        st.write("Task:", bundle["problem_type"])
        st.write("Target:", bundle["target_column"])
        st.write("Validation/test metrics are available in the AutoML run results. Upload a separate labelled dataset below for a fresh evaluation.")
        upload = st.file_uploader("Upload labelled evaluation data", type=["csv", "xlsx"], key="eval_file")
        if upload:
            try:
                ev = read_upload(upload)
                target = bundle["target_column"]
                missing = [c for c in bundle["feature_columns"] if c not in ev.columns]
                if target not in ev.columns or missing:
                    st.error(f"Required target/features missing. Target missing: {target not in ev.columns}; features missing: {missing}")
                else:
                    Xev = ev[bundle["feature_columns"]]
                    yev = ev[target]
                    valid = yev.notna()
                    Xev, yev = Xev.loc[valid], yev.loc[valid]
                    pred = bundle["pipeline"].predict(Xev)
                    if bundle["problem_type"] == "Classification":
                        c1,c2,c3,c4 = st.columns(4)
                        c1.metric("Accuracy", f"{accuracy_score(yev,pred):.2%}")
                        c2.metric("Precision", f"{precision_score(yev,pred,average='weighted',zero_division=0):.2%}")
                        c3.metric("Recall", f"{recall_score(yev,pred,average='weighted',zero_division=0):.2%}")
                        c4.metric("F1", f"{f1_score(yev,pred,average='weighted',zero_division=0):.2%}")
                        fig, ax = plt.subplots()
                        ConfusionMatrixDisplay.from_predictions(yev, pred, ax=ax)
                        st.pyplot(fig)
                    else:
                        c1,c2,c3 = st.columns(3)
                        c1.metric("MAE", f"{mean_absolute_error(yev,pred):.4f}")
                        c2.metric("RMSE", f"{np.sqrt(mean_squared_error(yev,pred)):.4f}")
                        score = r2_score(yev,pred) if pd.Series(yev).nunique() > 1 else np.nan
                        c3.metric("R²", f"{score:.4f}" if np.isfinite(score) else "Unavailable")
                        comparison = pd.DataFrame({"Actual": pd.Series(yev).reset_index(drop=True), "Predicted": pred})
                        comparison["Absolute Error"] = (comparison["Actual"] - comparison["Predicted"]).abs()
                        comparison["Percentage Error (%)"] = np.where(
                            comparison["Actual"].abs() > 1e-12,
                            comparison["Absolute Error"] / comparison["Actual"].abs() * 100,
                            np.nan
                        )
                        st.subheader("Actual vs Predicted")
                        st.dataframe(comparison.round(4), use_container_width=True)
                        st.download_button("Download evaluation details CSV", comparison.to_csv(index=False).encode("utf-8"), "evaluation_actual_vs_predicted.csv", "text/csv")
                        fig, ax = plt.subplots()
                        ax.scatter(comparison["Actual"], comparison["Predicted"])
                        lo = min(comparison["Actual"].min(), comparison["Predicted"].min())
                        hi = max(comparison["Actual"].max(), comparison["Predicted"].max())
                        ax.plot([lo, hi], [lo, hi], linestyle="--")
                        ax.set_xlabel("Actual")
                        ax.set_ylabel("Predicted")
                        ax.set_title("Actual vs Predicted")
                        st.pyplot(fig, use_container_width=True)
                        fig, ax = plt.subplots()
                        ax.scatter(comparison["Predicted"], comparison["Actual"] - comparison["Predicted"])
                        ax.axhline(0, linestyle="--")
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("Residual")
                        ax.set_title("Residual plot")
                        st.pyplot(fig, use_container_width=True)
                        if len(comparison) < 10:
                            st.warning("This evaluation set is very small; the metrics may be unstable.")
            except Exception as e:
                st.error(f"Evaluation failed: {e}")

elif menu == "Explainable AI":
    st.header("🧠 Explainable AI — Permutation Importance")
    paths = get_model_paths()
    if not paths:
        st.info("Run AutoML first.")
    else:
        path = st.selectbox("Saved model", paths, key="xai_model")
        bundle = joblib.load(path)
        st.success(f"Loaded {bundle['problem_type']} model: {bundle['model_name']}")
        upload = st.file_uploader("Upload labelled evaluation dataset", type=["csv", "xlsx"], key="xai_file")
        if upload:
            try:
                ev = read_upload(upload)
                target = bundle["target_column"]
                missing = [c for c in bundle["feature_columns"] if c not in ev.columns]
                if target not in ev.columns or missing:
                    st.error(f"Target/features missing. Target missing: {target not in ev.columns}; features missing: {missing}")
                else:
                    Xev = ev[bundle["feature_columns"]]
                    yev = ev[target]
                    valid = yev.notna()
                    Xev, yev = Xev.loc[valid], yev.loc[valid]
                    if len(Xev) < 5:
                        st.warning("At least five labelled rows are recommended.")
                    else:
                        scoring = "f1_weighted" if bundle["problem_type"] == "Classification" else "r2"
                        if bundle["problem_type"] == "Regression" and yev.nunique() < 2:
                            st.error("R² importance requires at least two target values.")
                        else:
                            with st.spinner("Calculating permutation importance..."):
                                imp = permutation_importance(
                                    bundle["pipeline"], Xev, yev,
                                    n_repeats=5, random_state=42,
                                    scoring=scoring, n_jobs=1
                                )
                            imp_df = pd.DataFrame({
                                "Feature": bundle["feature_columns"],
                                "Importance": imp.importances_mean,
                                "Std Dev": imp.importances_std
                            }).sort_values("Importance", ascending=False)
                            st.dataframe(imp_df, use_container_width=True)
                            st.bar_chart(imp_df.set_index("Feature")["Importance"])
                            st.caption("Importance is model- and dataset-specific. Correlated features can mask one another; this is not causal evidence.")
            except Exception as e:
                st.error(f"Explainability failed: {e}")
