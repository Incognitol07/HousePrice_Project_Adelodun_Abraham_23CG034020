import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


def load_data():
    # Use local train.csv provided by user
    data_path = "train.csv"
    print(f"Loading data from {data_path}...")
    if os.path.exists(data_path):
        data = pd.read_csv(data_path)
    else:
        # Fallback to absolute path if running from different cwd
        data = pd.read_csv(
            r"C:\Users\femia\Desktop\Code\CSC334\HousePrice_Project_Adelodun_Abraham_23CG034020\train.csv"
        )
    return data


def preprocess_and_train(data):
    # Selected features based on Prompt
    # OverallQual, GrLivArea, TotalBsmtSF, GarageCars, FullBath, YearBuilt
    selected_features = [
        "OverallQual",
        "GrLivArea",
        "TotalBsmtSF",
        "GarageCars",
        "FullBath",
        "YearBuilt",
    ]
    target = "SalePrice"

    # Check if columns exist
    missing_cols = [col for col in selected_features if col not in data.columns]
    if missing_cols:
        print(f"Error: Missing columns {missing_cols}")
        print("Available columns:", data.columns[:10])
        return null

    X = data[selected_features]
    y = data[target]

    # Preprocessing Pipeline
    # All selected features are numeric
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
        ]
    )

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    print("Training Random Forest Regressor...")
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)

    print("\nModel Evaluation:")
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print("R2 Score:", r2_score(y_test, y_pred))

    return pipeline


if __name__ == "__main__":
    if not os.path.exists("model"):
        os.makedirs("model")

    df = load_data()
    model = preprocess_and_train(df)

    if model:
        save_path = "model/house_price_model.pkl"
        joblib.dump(model, save_path)
        print(f"\nModel saved to {save_path}")
