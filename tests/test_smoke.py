import pandas as pd
from ml_engine.preprocessing import clean_dataset, create_preprocessor
from ml_engine.automl import detect_ml_task, prepare_supervised_data

def test_detect_classification():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "target": ["Y", "N", "Y", "N"]})
    assert detect_ml_task(df, "target") == "Classification"

def test_prepare_drops_loan_id_and_target():
    df = pd.DataFrame({
        "Loan_ID": [f"L{i}" for i in range(12)],
        "Income": list(range(10, 130, 10)),
        "Gender": ["M", "F"] * 6,
        "Loan_Status": ["Y", "N"] * 6
    })
    X, y = prepare_supervised_data(df, "Loan_Status", "Classification")
    assert "Loan_Status" not in X.columns
    assert "Loan_ID" not in X.columns
    assert len(X) == 12

def test_preprocessor_handles_missing_and_unseen_category():
    train = pd.DataFrame({"income": [10.0, None, 30.0], "area": ["urban", "rural", "urban"]})
    prep = create_preprocessor(train)
    prep.fit(train)
    transformed = prep.transform(pd.DataFrame({"income": [20.0], "area": ["semiurban"]}))
    assert transformed.shape[0] == 1


def test_numeric_salary_target_suggests_regression():
    df = pd.DataFrame({"Position": range(10), "Level": range(10),
                       "Salary": [50000, 60000, 70000, 80000, 90000,
                                  100000, 110000, 120000, 130000, 140000]})
    assert detect_ml_task(df, "Salary") == "Regression"

def test_numeric_status_target_name_suggests_classification():
    df = pd.DataFrame({"feature": range(12), "Loan_Status": [0, 1] * 6})
    assert detect_ml_task(df, "Loan_Status") == "Classification"
