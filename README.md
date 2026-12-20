# Rent Prediction Web App

A small Flask app that serves the Tel Aviv rent model from [project-yad2](https://github.com/yuvalebel/project-yad2). You fill in the apartment details in a form and get a predicted monthly rent.

Authors: Yuval Lebel, Maor Weissmann (Ariel University, 2025).

## How it works

- `assets_data_prep.py` – the same cleaning and feature preparation used in training, so a single form submission goes through exactly the same steps as the training data.
- `model_training.py` – trains an ElasticNet pipeline (StandardScaler + ElasticNetCV, 5-fold CV), compares it with decision tree and random forest regressors, and saves the model and feature list as `.pkl` files.
- `api.py` – Flask app. `/` shows the form, `/predict` prepares the input, aligns it to the training feature order and returns the prediction.

## Run it locally

```bash
pip install -r requirements.txt
python api.py
```

Then open http://localhost:5000. If the `.pkl` files are missing, the app trains the model first.

## Stack

Python, Flask, Pandas, scikit-learn, HTML/CSS
