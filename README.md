# 🤖 ML Studio Pro
### Intelligent AutoML & Machine Learning Platform

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)
![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-orange)
![Status](https://img.shields.io/badge/Status-Active-success)

**ML Studio Pro** is an interactive machine learning platform built with Python and Streamlit. It helps users explore datasets, preprocess data, train and compare machine learning models, evaluate performance, and understand model predictions through explainability techniques.

The platform aims to simplify the end-to-end machine learning workflow through a user-friendly interface.

---

## 🚀 Key Features

### 1. 📂 Dataset Manager
- Upload CSV and Excel datasets.
- Preview datasets.
- Inspect rows and columns.
- Identify missing values and duplicate records.

### 2. 📊 Exploratory Data Analysis
- Statistical summaries.
- Data distribution analysis.
- Correlation analysis.
- Visual exploration of features.

### 3. ⚙️ Data Preprocessing
- Handle missing values.
- Encode categorical features.
- Scale numerical features.
- Prepare datasets for machine learning.

### 4. 🧠 Model Training
- Train classification models.
- Train regression models.
- Compare machine learning algorithms.
- Evaluate model performance.

### 5. ⚡ Universal AutoML
- Automatic task detection.
- Compare multiple algorithms.
- Cross-validation for model selection.
- Independent holdout evaluation.
- Select the best-performing candidate.
- Save the final trained model.

### 6. 🔍 Clustering
- Explore unsupervised learning.
- Perform clustering analysis.
- Identify patterns in datasets.

### 7. 🎯 Prediction Engine
- Generate predictions using trained models.
- Support prediction workflows for new data.
- Save and reuse trained models.

### 8. 📈 Model Evaluation
- Accuracy
- Precision
- Recall
- F1 Score
- MAE
- RMSE
- R² Score

### 9. 🔬 Explainable AI
- Understand feature importance.
- Explore how input features influence model predictions.
- Use permutation importance for model interpretation.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Frontend | Streamlit |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost |
| Model Evaluation | Scikit-learn Metrics |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## 🏗️ Project Architecture

```text
              ML STUDIO PRO
                    |
                    v
             Dataset Upload
                    |
                    v
          Data Exploration (EDA)
                    |
                    v
             Preprocessing
                    |
                    v
           Problem Type Detection
                    |
             +------+------+
             |             |
             v             v
       Classification   Regression
             |             |
             +------+------+
                    |
                    v
              Model Training
                    |
                    v
                AutoML
                    |
                    v
           Cross-Validation
                    |
                    v
         Independent Holdout Test
                    |
                    v
             Model Evaluation
                    |
                    v
            Explainable AI
                    |
                    v
           Prediction & Saving
```

---

## 💻 Installation and Setup

### Prerequisites

- Python 3.10 or higher
- Git
- VS Code (recommended)

### Step 1: Clone the repository

```bash
git clone https://github.com/yashwanth86868/ML-Studio-Pro.git
```

### Step 2: Navigate to the project directory

```bash
cd ML-Studio-Pro
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📸 Application Screenshots

Screenshots will be added here to demonstrate:

- Home Dashboard
- Dataset Manager
- Data Analysis
- Preprocessing
- Model Training
- Universal AutoML
- Model Evaluation
- Explainable AI

---

## 🧪 Testing

Run the test suite using:

```bash
pytest -q
```

---

## 📌 Important Notes

- Model performance depends on dataset quality, size, and feature selection.
- Very small datasets can produce unstable evaluation metrics.
- Numeric targets generally default to regression; classification can be selected manually when appropriate.
- Datetime columns may require feature engineering before model training.
- Cross-validation and independent holdout evaluation are used to help reduce overfitting during model selection.

---

## 🔮 Future Improvements

- Advanced hyperparameter optimization.
- More machine learning algorithms.
- Improved automatic feature engineering.
- Advanced explainability with SHAP.
- Model deployment through REST APIs.
- Model monitoring and performance tracking.
- Cloud deployment.
- Enhanced dataset validation.

---

## 👨‍💻 Author

**Yashwanth Balija**

Aspiring AI Engineer | Machine Learning | Generative AI | Python

GitHub: [@yashwanth86868](https://github.com/yashwanth86868)

---

## ⭐ Support

If you find this project interesting, consider giving the repository a ⭐ on GitHub.

**Built with Python, Machine Learning, and Streamlit.**
