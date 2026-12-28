# AgroSmart: Crop Recommendation System

A machine learning web app that suggests a crop from soil and weather readings.

**[Open the live app](https://agrosmart-rajnandini.streamlit.app/)**

![Home page](images/app_home.png)
![Recommendation result](images/app_result.png)

## Features
- Top 3 crop matches with model scores
- Warnings for values outside the training range
- Comparison of your values with typical values for the crop
- Interactive data charts and model comparison

## Dataset
2,200 records, 7 input features and 22 crops, with 100 records per crop.
Source details are in [dataset/SOURCE.md](dataset/SOURCE.md).

## Results

| Model | CV accuracy | Test accuracy | F1-score |
|---|---|---|---|
| **Random Forest** | **99.43%** | **99.55%** | **99.55%** |
| Decision Tree | 98.52% | 97.95% | 97.94% |
| SVM | 97.90% | 98.41% | 98.40% |

Random Forest was selected using 5-fold cross-validation on the training data.

![Confusion matrix](images/confusion_random_forest.png)

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Joblib

## Run locally (Windows)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

## Project structure
```text
app.py             Web application
train_model.py     Model training and evaluation
dataset/           Data and source notes
notebooks/         Data cleaning and analysis
models/            Saved model and results
images/            Charts and screenshots
```

## Limitations
This is a student prototype. It does not consider soil type, irrigation, season,
pests or market prices, and accuracy on this dataset does not guarantee accuracy
on real farms.

## Author
Rajnandini Patil, KLS Gogte Institute of Technology
Data Science and Visualization course project