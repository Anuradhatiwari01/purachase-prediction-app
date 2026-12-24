# Customer Purchase Prediction

A Flask web app that predicts whether a customer will buy, from their age and estimated salary.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)

## How it works

1. `train_model.py` reads 400 customer records and splits them 80/20 for training and testing.
2. It scales age and salary with `StandardScaler` and trains a logistic regression model.
3. `app.py` loads the saved model and shows "Will Purchase" or "Will Not Purchase".

## Results

On the 80 test records:

| Metric | Score |
|---|---|
| Accuracy | 86% |
| Precision (buyers) | 90% |
| Recall (buyers) | 68% |

The model is usually right when it predicts a purchase, but it misses about a third of real buyers.

## Run it

You need Python 3.11 or newer.

```bash
git clone https://github.com/Anuradhatiwari01/purachase-prediction-app.git
cd purachase-prediction-app
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000.

The trained model is included. To train it again, run `python train_model.py`.

## Project structure

```
├── app.py                  # Web app
├── train_model.py          # Training and evaluation
├── requirements.txt
├── data/                   # Dataset
├── artifacts/              # Saved model and scaler
└── templates/              # Web page
```
