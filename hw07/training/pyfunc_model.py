"""Custom PyFunc для скоринга антифрода по готовому feature DataFrame."""

import mlflow.pyfunc
import numpy as np
import pandas as pd


class FraudPyFuncModel(mlflow.pyfunc.PythonModel):
    """Загружает CatBoost и возвращает P(fraud)."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext):
        from catboost import CatBoostClassifier
        self.model = CatBoostClassifier()
        self.model.load_model(context.artifacts["catboost_model"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        features = self.model.feature_names_
        missing = [name for name in features if name not in model_input.columns]
        if missing:
            raise ValueError(f"Отсутствуют признаки модели: {missing}")
        return self.model.predict_proba(model_input.loc[:, features])[:, 1]
