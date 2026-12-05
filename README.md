# ML Salary Prediction System

A machine-learning mini project that predicts an employee salary from age, gender, education level, job title and years of experience. It includes exploratory data analysis, preprocessing, model comparison, a Streamlit interface and an optional SHAP explanation.

## Project files

- `app.py` — Streamlit web application
- `train_model.py` — cleans the dataset, compares five regression models, and saves the best model
- `train_model.ipynb` — notebook version of the training script
- `EDA.ipynb` — original exploratory data analysis notebook
- `Data_Preprocessing.ipynb` — original preprocessing notebook
- `Salary_Data.csv` — project dataset
- `best_salary_model.pkl`, `scaler.pkl`, `model_columns.pkl` — generated model artifacts
- `style.css` — CSS rules recovered from the supplied project's original stylesheet
- `app_theme.css` — blue theme originally embedded in the supplied Streamlit app

## Run locally

Use Python 3.10 or 3.11 in a new virtual environment. From this folder run:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The app opens in your browser. If the model artifacts are missing or you change the dataset, run `python train_model.py` before starting Streamlit.

## Notes

- The training code splits the data before fitting preprocessing, preventing test-set leakage.
- One-hot encoding handles previously unseen category values safely. The application populates job-title options from the dataset instead of hard-coding a short list.
- Salary is displayed in the dataset's original numeric units. The source dataset does not identify a currency, so the app does not assume INR or USD.
- The career-growth chart is illustrative and is not a separate future-salary forecast.
- The original `style.css` file in the ZIP was not valid standalone CSS: it contained a Jupyter notebook JSON wrapper. The CSS rules inside it have been extracted unchanged into a valid `style.css`. The original blue CSS embedded in `app.py` is preserved separately as `app_theme.css` and is used by the app.

## Dataset columns

`Age`, `Gender`, `Education Level`, `Job Title`, `Years of Experience`, `Salary`.
