"""Сравниваем модели в MLflow и регистрируем победителя по MAE на валидации."""

import hashlib
import os
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from service.predict import FEATURES

DATA_PATH = Path("features/train_features.csv")
EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = "LinReg"
SEED = 42
CANDIDATES = ("median", "linear", "ridge_1", "ridge_100")


def load_data(path):
    df = pd.read_csv(path, usecols=["id", *FEATURES, "price"]).dropna()
    df = df[(df.price > 0) & (df.total_meters > 0) & (df.floors_count >= 1)]
    if df.id.duplicated().any() or len(df) < 50:
        raise ValueError("Для сравнения нужно минимум 50 записей без повторяющихся ID.")
    return df.set_index("id").sort_index().astype({
        "total_meters": "float64", "price": "float64", "floors_count": "int64",
        "rooms_1": "int64", "rooms_2": "int64", "rooms_3": "int64",
        "first_floor": "bool", "last_floor": "bool",
    })


def build_model(name):
    if name == "median":
        return DummyRegressor(strategy="median")
    if name == "linear":
        regressor = LinearRegression()
    elif name in ("ridge_1", "ridge_100"):
        regressor = Ridge(alpha=float(name.split("_")[1]))
    else:
        raise ValueError(name)
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), regressor),
        func=np.log1p, inverse_func=np.expm1,
    )


def evaluate(y, pred):
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
    }


def log_scores(prefix, y, pred):
    metrics = evaluate(y, pred)
    mlflow.log_metrics({f"{prefix}_{key}": value for key, value in metrics.items()})
    return metrics["mae"]


def log_predictions(filename, y, pred):
    frame = pd.DataFrame({"price": y, "prediction": pred, "abs_error": abs(y - pred)})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / filename
        frame.to_csv(path, index_label="id")
        mlflow.log_artifact(str(path), artifact_path="predictions")


def meter_reference(frame, folds):
    """В каждом разбиении считаем медиану цены метра только на обучающей части."""
    pred = np.empty(len(frame))
    for fit_idx, valid_idx in folds.split(frame):
        fit = frame.iloc[fit_idx]
        rate = (fit.price / fit.total_meters).median()
        pred[valid_idx] = frame.iloc[valid_idx].total_meters * rate
    return pred


def train():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    df = load_data(DATA_PATH)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED)
    X = train_df[list(FEATURES)]
    y = train_df.price
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    params = {
        "random_state": SEED, "cv_folds": 5, "n_train": len(y), "n_test": len(test_df),
        "features": ",".join(FEATURES),
        "data_dvc": yaml.safe_load(Path("data.dvc").read_text())["outs"][0]["md5"],
        "features_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
    }
    scores = {}
    with mlflow.start_run(run_name="comparison") as parent:
        mlflow.log_params(params)
        reference = meter_reference(train_df, folds)
        mlflow.log_metric("meter_cv_mae", mean_absolute_error(y, reference))
        for name in CANDIDATES:
            with mlflow.start_run(run_name=name, nested=True):
                model = build_model(name)
                mlflow.log_params({**params, "model": name, "log_target": name != "median"})
                if name.startswith("ridge"):
                    mlflow.log_param("alpha", model.regressor.steps[-1][1].alpha)
                predictions = cross_val_predict(model, X, y, cv=folds)
                scores[name] = log_scores("cv", y, predictions)
                log_predictions("validation.csv", y, predictions)
                model.fit(X, y)
                log_scores("train", y, model.predict(X))
                if name != "median":
                    coef = model.regressor_.steps[-1][1].coef_
                    mlflow.log_dict(dict(zip(FEATURES, coef.tolist(), strict=True)), "coefficients.json")
                print(f"{name}: CV MAE = {scores[name]:,.0f} RUB")

        winner = min(scores, key=scores.get)
        mlflow.log_param("winner", winner)
        mlflow.log_metric("cv_mae", scores[winner])
        mlflow.log_dict(scores, "comparison.json")
        best = build_model(winner).fit(X, y)
        test_pred = best.predict(test_df[list(FEATURES)])
        test_mae = log_scores("test", test_df.price, test_pred)
        log_predictions("test_predictions.csv", test_df.price, test_pred)
        rate = (y / X.total_meters).median()
        mlflow.log_metric("meter_test_mae", mean_absolute_error(test_df.price, test_df.total_meters * rate))
        info = mlflow.sklearn.log_model(
            best, name="model", input_example=X.head(3),
            pip_requirements=[
                f"scikit-learn=={sklearn.__version__}", f"pandas=={pd.__version__}",
                f"numpy=={np.__version__}", f"mlflow=={mlflow.__version__}",
            ],
        )
        restored = mlflow.pyfunc.load_model(info.model_uri)
        np.testing.assert_allclose(restored.predict(X.head(3)), best.predict(X.head(3)))
        version = mlflow.register_model(info.model_uri, REGISTERED_MODEL_NAME)
        client = MlflowClient()
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", version.version)
        print(f"Run {parent.info.run_id}: {winner}, test MAE = {test_mae:,.0f} RUB")
        print(f"{REGISTERED_MODEL_NAME} v{version.version} @champion")


if __name__ == "__main__":
    train()
