import os

import mlflow


def setup_mlflow():
    # Databricks if it's set up, otherwise a local sqlite file
    if "DATABRICKS_HOST" in os.environ:
        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(f"/Users/{os.environ['DATABRICKS_EMAIL']}/sleep-quality")
    else:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("sleep-quality")
    print("MLflow tracking:", mlflow.get_tracking_uri())
