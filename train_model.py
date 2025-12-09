# train_model.py

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def train_and_log():
    # 1. Load data
    iris = load_iris()
    X = iris.data
    y = iris.target

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Define model
    n_estimators = 100
    max_depth = 3
    clf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=42
    )

    # 4. Train
    clf.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")

    # 6. Set up MLflow (local folder 'mlruns')
    mlflow.set_experiment("iris-classifier-demo")

    with mlflow.start_run(run_name="rf_baseline") as run:
        # Log parameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        # Log metric
        mlflow.log_metric("accuracy", acc)

        # Log model artifact
        mlflow.sklearn.log_model(clf, artifact_path="model")

        print(f"MLflow run_id: {run.info.run_id}")

    # 7. Save model to local file for serving
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "iris_model.pkl")
    joblib.dump(clf, model_path)
    print(f"Saved trained model to {model_path}")

if __name__ == "__main__":
    train_and_log()
