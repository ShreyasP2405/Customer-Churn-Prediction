# Customer Churn Prediction

Customer churn is a major challenge for telecom providers: retaining existing subscribers is usually more cost-effective than acquiring new ones. This repository demonstrates a churn prediction workflow using machine learning, imbalanced-data handling, and an interactive Streamlit interface.

## What this project does

- Trains a churn prediction model using the `customer_churn.csv` dataset
- Encodes categorical variables and selects the best features with RFE
- Balances the dataset using SMOTE-ENN
- Builds an XGBoost classifier for churn prediction
- Exposes predictions through a Streamlit app for both existing and new customers

## Key technologies

- Python
- pandas, NumPy
- scikit-learn
- imbalanced-learn (SMOTE-ENN)
- XGBoost
- Streamlit
- joblib

## Features

- Label encoding for categorical fields
- Feature selection using Recursive Feature Elimination (RFE)
- Class imbalance handling with SMOTE-ENN
- Model training and serialization
- Streamlit web app for online prediction
- Manual input support for new customers
- Customer ID lookup for existing records

## Repository structure

```
Customer-Churn-Prediction-main/
├── app.py
├── customer_churn.csv
├── churn_model.pkl
├── model.ipynb
├── model.py
├── requirements.txt
├── train_model.py
├── README.md
├── output/
└── catboost_info/
```

## Getting started

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Train the model (optional if you already have a saved model):

   ```bash
   python train_model.py
   ```

   This script trains the model and saves files such as:
   - `models/churn_model.pkl`
   - `models/label_encoders.pkl`
   - `models/selected_features.pkl`

3. Run the Streamlit app:

   ```bash
   streamlit run app.py
   ```

4. Open the app in your browser to predict churn using existing customer IDs or manual feature input.

## Notes

- The dataset is stored in `customer_churn.csv` at the repository root.
- A pre-trained model artifact `churn_model.pkl` is available in the root directory.
- The notebook `model.ipynb` contains exploratory analysis and model evaluation examples.

## Files overview

- `app.py` — Streamlit application for churn prediction
- `train_model.py` — training script for model building and serialization
- `customer_churn.csv` — dataset used for training and prediction
- `model.ipynb` — Jupyter notebook with analysis and modeling experiments
- `model.py` — notebook-style script with exploratory steps and visualizations
- `requirements.txt` — required Python packages

## Usage

The Streamlit app allows you to:
- enter a `customerID` to auto-fill record values if available
- provide feature values manually for a new customer
- predict churn and view probability-based confidence

> Note: Performance may vary depending on dataset preprocessing and training settings.



