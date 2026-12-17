"""DVC entrypoint; invokes the teacher's unchanged preparation function."""
from pathlib import Path
import sys
import yaml
ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / 'common'
sys.path.insert(0, str(COMMON))
from prepare_fraud_dataset import prepare_fraud_dataset

if __name__ == '__main__':
    params = yaml.safe_load((ROOT/'hw07/dvc_pipeline/params.yaml').read_text())['split']
    # The original teacher's function hard-codes this cutoff.
    if str(params['test_cutoff_date']) != '2018-01-01':
        raise ValueError('Original common script requires cutoff 2018-01-01')
    prepare_fraud_dataset(COMMON/'raw', ROOT/'hw07/dvc_pipeline/data', random_seed=int(params['random_seed']))
