"""Point-in-time customer features, computed before each order (including ties)."""
from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['prior_orders_last_7d','avg_payment_value','max_installments_hist','credit_card_ratio']
KEY = 'customer_unique_id'

def build_features(orders: pd.DataFrame) -> pd.DataFrame:
    cols = [KEY, 'order_purchase_timestamp', 'total_payment_value', 'max_installments','has_credit_card']
    df = orders[cols].copy()
    if df.isna().any().any():
        raise ValueError('Missing source values for customer history')
    df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'], utc=True)
    df = df.sort_values('order_purchase_timestamp', kind='stable')
    # State: count, sum, max installments, number of card orders, timestamps (7d).
    state = defaultdict(lambda: [0, 0.0, 0, 0, deque()])
    records = []
    for ts, batch in groupby(df.itertuples(index=False, name=None), key=lambda row: row[1]):
        batch = list(batch)
        seen = set()
        for uid, _, amount, installments, card in batch:
            if uid in seen:
                continue
            seen.add(uid)
            n, total, maximum, cards, recent = state[uid]
            while recent and recent[0] < ts - pd.Timedelta(days=7):
                recent.popleft()
            records.append((uid, ts, ts, len(recent), total/n if n else 0., maximum, cards/n if n else 0.))
        # All orders at the same timestamp are excluded from each other's history.
        for uid, _, amount, installments, card in batch:
            s = state[uid]
            s[0] += 1; s[1] += float(amount); s[2] = max(s[2], int(installments)); s[3] += int(card)
            s[4].append(ts)
    result = pd.DataFrame(records, columns=[KEY,'event_timestamp','created_timestamp',*FEATURES])
    return result.astype({'prior_orders_last_7d':'int64','avg_payment_value':'float32','max_installments_hist':'int64','credit_card_ratio':'float32'})

if __name__ == '__main__':
    data = ROOT/'dvc_pipeline/data'
    orders = pd.concat([pd.read_parquet(data/f'{split}_fraud.parquet') for split in ('train','test')], ignore_index=True)
    features = build_features(orders)
    path = ROOT/'feature_store/data/customer_features.parquet'
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(path, index=False)
    print(f'{len(features)} customer snapshots; {features.event_timestamp.min()} .. {features.event_timestamp.max()} -> {path}')
