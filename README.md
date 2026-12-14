# ML Studio Pro — Ready-to-run project

A Streamlit tabular machine-learning application with dataset inspection, EDA, preprocessing, manual training, clustering, AutoML, batch prediction, evaluation and permutation importance.

## Requirements
- Python 3.10–3.12 recommended
- Windows, macOS or Linux

## Windows setup

Open PowerShell in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, run Streamlit using:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## First AutoML run
1. Open **AutoML**.
2. Upload a CSV or XLSX file.
3. Select the target column.
4. Confirm Classification or Regression. The automatic suggestion is only a heuristic.
5. Click **Run AutoML**.
6. Review cross-validation results and the independent holdout test metrics.
7. Download the saved model bundle if required.

## Important modelling notes
- Identifier columns with common names such as `Loan_ID`, `id`, `user_id`, and `customer_id` are excluded from features. Review this rule for your own data.
- Preprocessing is fitted inside each model pipeline and therefore inside each cross-validation fold.
- The holdout set is used once for final evaluation after cross-validation selects an algorithm. Avoid repeatedly tuning against the same holdout set.
- The saved deployment pipeline is refitted on all labelled rows after holdout evaluation. The reported holdout metrics come from the separate pre-refit test pipeline.
- This project is for learning and prototyping. Do not use predictions as the sole basis for real loan decisions. Check fairness, privacy, regulatory and domain requirements.
- Datetime columns are not automatically engineered. Convert them into suitable numeric/categorical features or remove them before training.
- Very high-cardinality text columns and free-form text need specialised processing and are not automatically handled as NLP.
- Classification task detection is heuristic. Always verify the suggested task in the UI.
- KNN and SVM can be slow on large datasets; reduce rows or configure models appropriately.

## Saved models
Model bundles are written under `models/`. Do not load model files from untrusted sources.


## Universal AutoML notes

- Upload CSV or XLSX datasets and select the target column.
- Text/category/boolean targets are suggested as classification. Numeric targets are suggested as regression by default; numeric-coded classes can be selected manually in the task control.
- AutoML selects algorithms using cross-validation on the training partition and reports final metrics on a separate holdout partition. The saved deployment pipeline is then refitted on all labelled rows.
- Very small datasets trigger warnings. A dataset with only 10 rows can technically run, but a 2-row holdout is far too small for a reliable estimate. Collect substantially more representative rows before relying on predictions.
- Regression results include actual-versus-predicted values, absolute error, percentage error (undefined when actual value is zero), a scatter plot, residual plot, and downloadable CSV.
- Datetime feature columns must be converted into useful numeric or categorical features before training.
