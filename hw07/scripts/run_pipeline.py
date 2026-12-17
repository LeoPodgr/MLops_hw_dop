"""Run after uv sync. All subprocesses fail fast. No synthetic data fallback."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

HW = Path(__file__).resolve().parents[1]
ROOT = HW.parent
RAW = ROOT/'common/raw'
REQUIRED = ['orders','customers','order_items','order_payments','products','sellers']

def run(*args, cwd=HW):
    print('>>>', ' '.join(map(str,args)), flush=True)
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)

def wait_mlflow(uri):
    for _ in range(120):
        try:
            with urllib.request.urlopen(uri.rstrip('/') + '/health', timeout=3) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(2)
    raise RuntimeError('MLflow unavailable; inspect docker compose logs mlflow')

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--n-trials',type=int,default=5); parser.add_argument('--push-dvc',action='store_true'); parser.add_argument('--inside-docker',action='store_true'); args=parser.parse_args()
    missing = [f'olist_{name}_dataset.csv' for name in REQUIRED if not (RAW/f'olist_{name}_dataset.csv').is_file()]
    if missing:
        raise SystemExit('Download https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce and extract to '+str(RAW)+'\nMissing: '+', '.join(missing))
    for cmd in ('git','dvc','feast') + (() if args.inside_docker else ('docker',)):
        if not shutil.which(cmd): raise SystemExit(f'Command not available: {cmd}')
    os.environ.setdefault('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000')
    if args.inside_docker:
        run('git','config','--global','--add','safe.directory',str(ROOT))
        shutil.copyfile('/opt/project/uv.lock', HW/'uv.lock')
    os.environ.pop('HPO_FAST',None)
    if not (ROOT/'.git').exists(): run('git','init','--quiet','--initial-branch=main',cwd=ROOT)
    if not (ROOT/'.dvc').exists(): run('dvc','init','--quiet',cwd=ROOT)
    run('dvc','add','--quiet','common/raw',cwd=ROOT)
    run('dvc','repro','dvc_pipeline/dvc.yaml')
    if not args.inside_docker:
        run('docker','compose','up','-d','--build')
    wait_mlflow(os.environ['MLFLOW_TRACKING_URI'])
    run('feast','apply',cwd=HW/'feature_store')
    sys.path.insert(0,str(HW/'training'))
    from train_optuna import run_hpo_study
    from promote_model import promote_to_champion
    from verify_online import verify
    parent = run_hpo_study(args.n_trials)
    promote_to_champion(parent)
    verify()
    run(sys.executable,'-m','pytest','tests','-v')
    if args.push_dvc:
        os.environ['AWS_ACCESS_KEY_ID']='minio_admin'; os.environ['AWS_SECRET_ACCESS_KEY']='minio_password'; os.environ['AWS_DEFAULT_REGION']='us-east-1'
        run('dvc','remote','add','-f','localminio','s3://dvc-storage',cwd=ROOT)
        run('dvc','remote','modify','localminio','endpointurl',os.getenv('DVC_S3_ENDPOINT','http://127.0.0.1:9000'),cwd=ROOT)
        run('dvc','push','-r','localminio',cwd=ROOT)
    run('dvc','status',cwd=ROOT)
    print('Pipeline completed; run ID:',parent)

if __name__=='__main__': main()
