# Credit Card Approval Prediction

A machine learning web app that predicts whether a credit card application will be **approved** or **rejected**, based on applicant demographic, financial, and employment information. Built with **scikit-learn** and served through a **Flask** web interface.

## Overview

The project uses two public datasets — `application_record.csv` (applicant demographics) and `credit_record.csv` (historical credit/payment status) — merged together to build a labeled dataset for a binary classification task. Several models (Logistic Regression, Random Forest, Decision Tree) were trained and evaluated in the accompanying Jupyter notebook, and the final trained model is saved as `model.pkl` and served through a simple Flask app with an HTML form.

## Project Structure

```
credit-card-approval/
├── app.py                     # Flask application (routes + prediction logic)
├── model.pkl                  # Trained, serialized scikit-learn model
├── creditcard.ipynb           # Notebook: EDA, preprocessing, model training/evaluation
├── application_record.csv     # Applicant demographic/financial data
├── credit_record.csv          # Historical credit record / repayment status
├── templates/
│   ├── index.html             # Input form
│   └── result.html            # Prediction result page
├── static/
│   └── style.css              # Styling
└── requirements.txt           # Python dependencies
```

## Features Used

The model is trained on the following applicant attributes:

| Feature | Description |
|---|---|
| Gender | Applicant's gender |
| Own Car | Whether the applicant owns a car |
| Own Realty | Whether the applicant owns real estate |
| Children | Number of children |
| Total Income | Annual income |
| Income Type | Working / Commercial Associate / Pensioner / State Servant |
| Education | Education level |
| Family Status | Marital status |
| Housing Type | Type of housing |
| Days Birth | Age in days (negative, relative to application date) |
| Days Employed | Employment duration in days (negative, relative to application date) |
| Mobile / Work Phone / Phone / Email | Contact flags |
| Occupation Type | Job category |
| Family Members | Household size |

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
git clone <repo-url>
cd credit-card-approval
pip install -r requirements.txt
```

### Run the app

```bash
python app.py
```

The app will start in debug mode at `http://127.0.0.1:5000/`.

### Usage

1. Open the app in your browser.
2. Fill in the applicant details in the form.
3. Click **Predict**.
4. The result page will display **Credit Card Approved** or **Credit Card Rejected**.

## Model Training

The notebook `creditcard.ipynb` covers the full pipeline:

1. **Data loading & exploration** — merging `application_record.csv` and `credit_record.csv`, inspecting distributions and correlations.
2. **Cleaning** — dropping duplicates, handling missing values.
3. **Encoding** — label-encoding categorical features.
4. **Train/test split** — 80/20 split, stratified on the target.
5. **Model comparison** — Logistic Regression, Random Forest, and Decision Tree classifiers evaluated with accuracy, confusion matrix, and classification report.
6. **Serialization** — the final model is exported with `pickle` to `model.pkl` for use by the Flask app.

To retrain the model, run the notebook end-to-end; it will overwrite `model.pkl`.

## Tech Stack

- **Python**
- **scikit-learn** — model training
- **pandas / numpy** — data processing
- **Flask** — web app / API
- **Bootstrap 5** — front-end styling

## requirements.txt

```
flask
numpy
pandas
scikit-learn
```

## Notes / Future Improvements

- Add input validation and a proper JSON API endpoint alongside the HTML form.
- Persist the label encoders/scalers used during training (currently only the model is serialized) to guarantee consistent preprocessing at inference time.
- Add class-imbalance handling (e.g., SMOTE) if the approval/rejection classes are skewed.
- Add unit tests and a `requirements.txt` pinned to specific versions.

## License

Add a license of your choice (e.g., MIT) here.
