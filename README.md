# ANN Customer Churn Prediction

An Artificial Neural Network (ANN) that predicts whether a bank customer is likely to leave (churn), with an interactive Streamlit app for single-customer predictions.

## Project Overview

Banks lose revenue when customers close their accounts. This project trains a binary classifier on customer records to estimate each customer's churn probability, so the bank can target retention efforts.

The project includes:
- Data preprocessing (encoding, scaling)
- An ANN classifier built with TensorFlow/Keras
- Training with Early Stopping and TensorBoard logging
- A Streamlit web app that loads the trained model and returns a churn prediction

## Dataset

`Churn_Modelling.csv` contains 10,000 customer records with 14 columns.

- **Target:** `Exited` (1 = customer left, 0 = customer stayed)
- **Dropped columns:** `RowNumber`, `CustomerId`, `Surname` (identifiers with no predictive value)
- **Features used (12 after encoding):** CreditScore, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, and one-hot encoded Geography (France, Germany, Spain)

## Model Architecture

| Layer | Units | Activation |
|---|---|---|
| Input | 12 | - |
| Dense (hidden 1) | 64 | ReLU |
| Dense (hidden 2) | 34 | ReLU |
| Dense (output) | 1 | Sigmoid |

- **Loss:** binary cross-entropy
- **Optimizer:** Adam
- **Training:** up to 100 epochs, with EarlyStopping (monitor `val_loss`, patience 5, restore best weights)

## Results

| Metric | Value |
|---|---|
| Validation accuracy | ~86.4% |

The 80/20 split uses `random_state=42`. The validation set is the 20% test split, which is also used by Early Stopping, so this figure is slightly optimistic. A separate hold-out set would give a more reliable estimate.

## Repository Structure

```
├── app.py                      # Streamlit prediction app
├── experiments.ipynb           # Data preprocessing, model training, evaluation
├── salaryregression.ipynb      # ANN regression experiment (predicts EstimatedSalary)
├── Churn_Modelling.csv         # Dataset
├── model.h5                    # Trained churn model
├── regression_model.h5         # Trained salary regression model
├── scaler.pkl                  # Fitted StandardScaler
├── label_encoder_gender.pkl    # Fitted LabelEncoder for Gender
├── one_hot_encoder_geo.pkl     # Fitted OneHotEncoder for Geography
├── requirements.txt            # Python dependencies
└── regressionlogs/             # TensorBoard logs for the regression model
```

## Installation

Requires Python 3.11 

```bash
git clone https://github.com/anush07-tech/ANN-Classification-Churn.git
cd ANN-Classification-Churn
pip install -r requirements.txt
```

## Usage

### Run the Streamlit app

```bash
streamlit run app.py
```

Enter a customer's geography, gender, age, balance, credit score, estimated salary, tenure, number of products, credit card status, and active-member status, then click **predict**. The app shows the churn probability and whether the customer is likely to churn (probability above 0.5).

### Retrain the model

Open `experiments.ipynb` in Jupyter and run all cells. This regenerates `model.h5` and the `.pkl` encoder and scaler files.

### View training logs

```bash
tensorboard --logdir logs/fit
```

## Technologies

Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib, Streamlit, TensorBoard

## Author

Anush A
