# Credit Card Fraud Detection

## Overview
A Machine Learning-based Credit Card Fraud Detection project developed independently to identify potentially fraudulent transactions using the XGBoost algorithm.

This project includes data preprocessing, model training, evaluation, and an interactive Streamlit dashboard for analysing transaction data.

## Features
- Data preprocessing and cleaning
- Machine Learning using XGBoost
- Credit card transaction classification
- Fraud probability-based prediction
- Interactive Streamlit dashboard
- Transaction summary and visualisation
- Downloadable prediction results

## Technologies Used
- Python
- XGBoost
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib / Plotly

## Project Structure

```text
Fraud-Detection/
│
└── Version_1/
    ├── .streamlit/
    │   └── config.toml
    ├── app.py
    ├── final.ipynb
    ├── fraud_model.pkl
    ├── requirements.txt
    ├── run.bat
    └── README.md
```

## Model Evaluation
The XGBoost model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- PR-AUC

## How to Run

1. Clone this repository.
2. Open the `Version_1` folder.
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

##Dataset
The project uses a credit card transaction dataset containing transaction details and fraud labels.
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Note
This project is intended for educational and demonstration purposes. Model predictions should not be treated as definitive financial decisions.
