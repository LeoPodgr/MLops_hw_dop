"""Проверка чтения реальных клиентских признаков из Redis через Feast."""

import argparse
from pathlib import Path

import pandas as pd
from feast import FeatureStore

FEATURES = [
    "prior_orders_last_7d", "avg_payment_value",
    "max_installments_hist", "credit_card_ratio",
]


def check_online(customer_unique_id: str):
    store = FeatureStore(repo_path=str(Path(__file__).resolve().parent))
    response = store.get_online_features(
        features=[f"customer_activity_features:{name}" for name in FEATURES],
        entity_rows=[{"customer_unique_id": customer_unique_id}],
    ).to_dict()
    missing = [name for name in FEATURES
               if name not in response or len(response[name]) != 1
               or pd.isna(response[name][0])]
    if missing:
        raise RuntimeError(f"Redis не вернул признаки {missing} для customer_unique_id={customer_unique_id}")
    print(response)
    return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("customer_unique_id", help="Реальный customer_unique_id из исходного Parquet")
    check_online(parser.parse_args().customer_unique_id)
