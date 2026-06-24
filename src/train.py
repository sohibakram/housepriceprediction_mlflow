import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

import mlflow
import mlflow.sklearn


# =========================
# 1. MLflow setup (ONLY ONCE)
# =========================
mlflow.set_tracking_uri(
    "sqlite:///C:/Users/HP/Desktop/housepriceprediction_mlflow/mlflow.db"
)
mlflow.set_experiment("house_price_prediction")


# =========================
# 2. Load dataset
# =========================
df = pd.read_csv(r"c:\Users\HP\Downloads\Housing.csv")


# =========================
# 3. Preprocessing
# =========================
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])


# =========================
# 4. Split data
# =========================
X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================
# 5. Models
# =========================
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42)
}


# =========================
# 6. MLflow training loop
# =========================
for name, model in models.items():

    with mlflow.start_run():

        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Logging
        mlflow.log_param("model_name", name)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        mlflow.sklearn.log_model(model, "model")

        print(f"{name} logged to MLflow | MAE: {mae:.2f} | R2: {r2:.2f}")