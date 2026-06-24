import mlflow

mlflow.set_tracking_uri("sqlite:///C:/Users/HP/Desktop/housepriceprediction_mlflow/mlflow.db")
mlflow.set_experiment("final_test")

with mlflow.start_run():
    mlflow.log_metric("accuracy", 0.99)
    print("RUN CREATED")