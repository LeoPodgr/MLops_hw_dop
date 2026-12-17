param([int]$Trials = 5, [switch]$PushDvc)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$Root = Split-Path -Parent $PSScriptRoot
$Raw = Join-Path $Root 'common\raw'
foreach ($Name in @('orders','customers','order_items','order_payments','products','sellers')) {
    if (!(Test-Path (Join-Path $Raw "olist_${Name}_dataset.csv"))) {
        throw "Missing olist_${Name}_dataset.csv. Download https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce and extract CSV files into $Raw"
    }
}
if (!(Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Install and start Docker Desktop first.' }
& docker info --format '{{.ServerVersion}}'
if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop (Linux containers).' }
& docker compose up -d --build
if ($LASTEXITCODE -ne 0) { throw 'Infrastructure startup failed.' }
& docker compose --profile tools build runner
if ($LASTEXITCODE -ne 0) { throw 'Runner build failed.' }
$Options = @('--inside-docker', '--n-trials', "$Trials")
if ($PushDvc) { $Options += '--push-dvc' }
& docker compose --profile tools run --rm --no-deps runner python scripts/run_pipeline.py @Options
if ($LASTEXITCODE -ne 0) { throw 'Pipeline failed. Read the actual error above.' }
