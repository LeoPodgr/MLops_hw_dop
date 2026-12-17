"""Historical replay: materialize Olist dates, compare online vs offline, score Champion."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import mlflow
from feast import FeatureStore
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'training'))
from train_optuna import FEATURE_COLS, MLFLOW_TRACKING_URI
from promote_model import REGISTERED_MODEL_NAME

def verify(materialize=True):
    store = FeatureStore(repo_path=str(ROOT/'feature_store'))
    snapshots = pd.read_parquet(ROOT/'feature_store/data/customer_features.parquet')
    if materialize:
        start = snapshots.event_timestamp.min().to_pydatetime()
        end = (snapshots.event_timestamp.max() + pd.Timedelta(seconds=1)).to_pydatetime()
        store.materialize(start_date=start, end_date=end)
    # Replay the last order of one customer, preferably with previous orders.
    candidates = snapshots.sort_values('event_timestamp').groupby('customer_unique_id', sort=False).tail(1)
    expected = candidates.sort_values(['prior_orders_last_7d','event_timestamp']).iloc[-1]
    key = expected.customer_unique_id
    refs = [f'customer_activity_features:{f}' for f in FEATURE_COLS[-4:]]
    online = store.get_online_features(features=refs, entity_rows=[{'customer_unique_id':key}]).to_dict()
    actual = [online[f][0] for f in FEATURE_COLS[-4:]]
    np.testing.assert_allclose(np.array(actual,dtype=float), expected[FEATURE_COLS[-4:]].to_numpy(dtype=float), rtol=1e-5, atol=1e-6)
    orders = pd.concat([pd.read_parquet(ROOT/'dvc_pipeline/data'/f'{s}_fraud.parquet') for s in ('train','test')], ignore_index=True)
    orders['event_timestamp'] = pd.to_datetime(orders.order_purchase_timestamp, utc=True)
    selected = orders.loc[(orders.customer_unique_id == key)&(orders.event_timestamp == expected.event_timestamp)].head(1).copy()
    assert len(selected) == 1
    for name,value in zip(FEATURE_COLS[-4:],actual):
        selected[name] = value
    X = selected[FEATURE_COLS].astype('float64')
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model = mlflow.pyfunc.load_model(f'models:/{REGISTERED_MODEL_NAME}@Champion')
    prediction = float(np.asarray(model.predict(X)).ravel()[0])
    assert 0. <= prediction <= 1.
    print('Redis verified:', online)
    print('Champion historical replay:', selected.order_id.iloc[0], prediction)
    return prediction

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--no-materialize', action='store_true')
    verify(not p.parse_args().no_materialize)
