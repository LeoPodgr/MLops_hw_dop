from pathlib import Path
import sys
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_features import build_features, FEATURES

def test_history_strict_and_7d():
    df = pd.DataFrame({'customer_unique_id':['a','a','a','a','b'], 'order_purchase_timestamp':['2017-12-25','2018-01-01','2018-01-01','2018-01-10','2018-01-01'], 'total_payment_value':[10,20,30,40,90], 'max_installments':[2,4,6,8,1], 'has_credit_card':[1,0,1,1,0]})
    out = build_features(df)
    a = out[out.customer_unique_id=='a']
    assert len(a)==3
    np.testing.assert_allclose(a[FEATURES].to_numpy(),[[0,0,0,0],[1,10,2,1],[0,20,6,2/3]],rtol=1e-6)
    assert (out.loc[out.customer_unique_id=='b', FEATURES]==0).all().all()

def test_future_and_target_do_not_affect_history():
    df = pd.DataFrame({'customer_unique_id':['a','a','a'], 'order_purchase_timestamp':['2017-12-25','2018-01-01','2018-01-10'], 'total_payment_value':[10,20,30], 'max_installments':[2,4,6], 'has_credit_card':[1,0,1], 'is_fraud':[0,1,0]})
    changed = df.copy(); changed.loc[2,'total_payment_value']=99999; changed['is_fraud']=1-df['is_fraud']
    pd.testing.assert_frame_equal(build_features(df),build_features(changed))
