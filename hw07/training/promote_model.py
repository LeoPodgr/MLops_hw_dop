"""Регистрация Custom PyFunc и присвоение алиаса Champion."""

import os
import mlflow
from mlflow.tracking import MlflowClient

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
REGISTERED_MODEL_NAME = "OlistGuard_FraudClassifier"


def promote_to_champion(run_id: str):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    run = client.get_run(run_id)
    if run.info.status != "FINISHED":
        raise ValueError(f"Запуск {run_id} не завершён успешно: {run.info.status}")
    # MLflow 3: используем точный URI модели, записанный при её упаковке.
    model_uri = run.data.tags.get("pyfunc_model_uri", f"runs:/{run_id}/model")
    mlflow.pyfunc.load_model(model_uri)  # проверяем доступность артефакта
    model_version = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME, "Champion", model_version.version
    )
    actual = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "Champion")
    if str(actual.version) != str(model_version.version):
        raise RuntimeError("Алиас Champion не указывает на зарегистрированную версию")
    print(f"Champion: models:/{REGISTERED_MODEL_NAME}@Champion (v{actual.version})")
    return model_version


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="RUN_ID родительского HPO-запуска")
    args = parser.parse_args()
    promote_to_champion(args.run_id)
