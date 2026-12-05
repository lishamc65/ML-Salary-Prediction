"""Train and compare salary-prediction regression models."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Salary_Data.csv"


def main():
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    required = ["Age", "Gender", "Education Level", "Job Title", "Years of Experience", "Salary"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = data[required].copy()
    for column in ["Age", "Years of Experience", "Salary"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["Salary"])
    data = data[data["Salary"] > 1000].copy()
    for column in ["Age", "Years of Experience"]:
        data[column] = data[column].fillna(data[column].median())
    for column in ["Gender", "Education Level", "Job Title"]:
        data[column] = data[column].fillna(data[column].mode().iloc[0]).astype(str).str.strip()

    X = data.drop(columns="Salary")
    y = data["Salary"]
    numeric_features = ["Age", "Years of Experience"]
    categorical_features = ["Gender", "Education Level", "Job Title"]

    # Split BEFORE fitting preprocessing to prevent test-data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    }

    results = []
    best_pipeline = None
    best_name = None
    best_r2 = float("-inf")

    for name, estimator in models.items():
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric_features),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ],
            remainder="drop",
        )
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        score = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        results.append({"Model": name, "R2 Score": score, "MAE": mae, "RMSE": rmse})
        print(f"{name}: R2={score:.4f}, MAE={mae:,.2f}, RMSE={rmse:,.2f}")
        if score > best_r2:
            best_r2, best_name, best_pipeline = score, name, pipeline

    # Refit the selected model on all available cleaned data for deployment.
    best_pipeline.fit(X, y)
    feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    joblib.dump(best_pipeline, BASE_DIR / "best_salary_model.pkl")
    joblib.dump(best_pipeline.named_steps["preprocessor"].named_transformers_["num"], BASE_DIR / "scaler.pkl")
    joblib.dump(feature_names, BASE_DIR / "model_columns.pkl")
    pd.DataFrame(results).sort_values("R2 Score", ascending=False).to_csv(BASE_DIR / "model_comparison.csv", index=False)
    print(f"\nBest model: {best_name} (R2={best_r2:.4f})")
    print("Saved best_salary_model.pkl, scaler.pkl, model_columns.pkl and model_comparison.csv")


if __name__ == "__main__":
    main()
