"""Optuna HPO, nested MLflow runs и упаковка финального Custom PyFunc."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.metadata import version

import mlflow
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from pyfunc_model import FraudPyFuncModel

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"
SEED = 42

FEATURE_COLS = [
    "total_items_count",
    "total_products_price",
    "total_freight_value",
    "freight_ratio",
    "total_payment_value",
    "max_installments",
    "payment_sequential_count",
    "has_credit_card",
    "has_voucher",
    "has_boleto",
    "order_hour",
    "order_dayofweek",
    "prior_orders_last_7d", "avg_payment_value",
    "max_installments_hist", "credit_card_ratio",
]


def join_customer_features(df, store):
    keys = ["customer_unique_id", "event_timestamp"]
    names = FEATURE_COLS[-4:]
    refs = [f"customer_activity_features:{name}" for name in names]
    if df[keys].isna().any().any():
        raise RuntimeError("Missing customer ID or event timestamp")
    # Feast File Offline Store may collapse equal entity/time requests.
    # Query each key once, then attach the same snapshot to every order.
    entities = df[keys].drop_duplicates().reset_index(drop=True)
    historical = store.get_historical_features(
        entity_df=entities, features=refs
    ).to_df()[keys + names].copy()
    historical["event_timestamp"] = pd.to_datetime(
        historical["event_timestamp"], utc=True
    )
    if historical.duplicated(keys).any():
        raise RuntimeError("Feast returned duplicate customer/time keys")
    if len(historical) != len(entities):
        raise RuntimeError(f"Feast returned {len(historical)} snapshots for {len(entities)} requested keys")
    result = df.merge(historical, on=keys, how="left", validate="many_to_one", sort=False)
    missing = result[FEATURE_COLS].isna().sum()
    if len(result) != len(df) or missing.any():
        raise RuntimeError(f"Historical join: {len(df)} -> {len(result)} rows; missing: {missing[missing > 0].to_dict()}")
    result[FEATURE_COLS] = result[FEATURE_COLS].astype("float64")
    print(f"Feast historical join: {len(df)} orders, {len(entities)} unique keys, {len(result)} output rows", flush=True)
    return result


def load_split(split):
    from feast import FeatureStore
    project = Path(__file__).resolve().parents[1]
    path = project / "dvc_pipeline" / "data" / f"{split}_fraud.parquet"
    df = pd.read_parquet(path)
    df["event_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"], utc=True)
    store = FeatureStore(repo_path=str(project / "feature_store"))
    return join_customer_features(df, store)


def load_data():
    return load_split("train")


def run_hpo_study(n_trials: int = 5, evaluate_test: bool = True):
    if n_trials < 1:
        raise ValueError("n_trials должен быть положительным")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()
    missing = set(FEATURE_COLS + ["is_fraud"]) - set(df.columns)
    if missing:
        raise ValueError(f"В датасете отсутствуют колонки: {sorted(missing)}")
    X = df[FEATURE_COLS].astype("float64")
    y = df["is_fraud"].copy()
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("is_fraud должен содержать оба класса 0 и 1 без пропусков")
    y = y.astype(int)
    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    n_splits = min(3, n_neg, n_pos)
    if n_splits < 2:
        raise ValueError("Для стратифицированной CV нужны хотя бы 2 объекта каждого класса")
    scale_pos_weight = float(n_neg / n_pos)
    fast = os.getenv("HPO_FAST") == "1"
    iterations = 30 if fast else 300
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    with mlflow.start_run(run_name="optuna_study_master") as parent_run:
        mlflow.log_params({
            "n_trials": n_trials, "scale_pos_weight": scale_pos_weight,
            "cv_folds": n_splits, "random_seed": SEED,
            "iterations": iterations, "hpo_fast": fast,
        })
        mlflow.set_tag("validation_metric", "average_precision_score")

        def objective(trial: optuna.Trial) -> float:
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            }
            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                scores = []
                for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
                    y_train = y.iloc[train_idx]
                    fold_weight = float((y_train == 0).sum() / (y_train == 1).sum())
                    model = CatBoostClassifier(
                        **params, iterations=iterations, scale_pos_weight=fold_weight,
                        random_seed=SEED, verbose=False, thread_count=2,
                        allow_writing_files=False,
                    )
                    model.fit(X.iloc[train_idx], y_train)
                    probabilities = model.predict_proba(X.iloc[val_idx])[:, 1]
                    score = float(average_precision_score(y.iloc[val_idx], probabilities))
                    scores.append(score)
                    mlflow.log_metric("fold_pr_auc", score, step=fold)
                mean_pr_auc = float(np.mean(scores))
                mlflow.log_metrics({
                    "val_pr_auc": mean_pr_auc,
                    "val_pr_auc_std": float(np.std(scores)),
                })
                return mean_pr_auc

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
        )
        study.optimize(objective, n_trials=n_trials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", float(study.best_value))
        print(f"Лучший trial: {study.best_trial.number}, CV PR-AUC: {study.best_value:.4f}")

        best_model = CatBoostClassifier(
            **study.best_params, iterations=iterations,
            scale_pos_weight=scale_pos_weight, random_seed=SEED,
            verbose=False, thread_count=2, allow_writing_files=False,
        )
        best_model.fit(X, y)
        if evaluate_test:
            test = load_split("test")
            if set(test["is_fraud"].unique()) != {0, 1}:
                raise ValueError("Test split must have both classes")
            test_pred = best_model.predict_proba(test[FEATURE_COLS])[:, 1]
            mlflow.log_metrics({"test_pr_auc": float(average_precision_score(test["is_fraud"], test_pred)),
                                "test_roc_auc": float(roc_auc_score(test["is_fraud"], test_pred))})
            print("Test PR-AUC:", average_precision_score(test["is_fraud"], test_pred))
        example = X.head(5).copy()
        signature = infer_signature(example, best_model.predict_proba(example)[:, 1])
        with TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "fraud_model.cbm"
            best_model.save_model(str(model_path))
            model_info = mlflow.pyfunc.log_model(
                name="model",
                python_model=FraudPyFuncModel(),
                artifacts={"catboost_model": str(model_path)},
                code_paths=[str(Path(__file__).with_name("pyfunc_model.py"))],
                signature=signature,
                input_example=example,
                pip_requirements=[
                    f"{package}=={version(package)}"
                    for package in ("mlflow", "catboost", "numpy", "pandas", "cloudpickle")
                ],
            )
        mlflow.set_tag("pyfunc_model_uri", model_info.model_uri)
        print(f"Custom PyFunc: {model_info.model_uri}")
        print(f"RUN_ID: {parent_run.info.run_id}")
        return parent_run.info.run_id


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trials", type=int, default=5)
    args = parser.parse_args()
    run_hpo_study(n_trials=args.n_trials)
