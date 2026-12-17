# HW07 — OlistGuard

Цель работы — построить пайплайн обнаружения мошеннических заказов с использованием DVC, Feast, Optuna и MLflow.

## Стек

- DVC — версионирование данных и воспроизводимая подготовка датасета.
- Feast — хранение и получение признаков (Parquet и Redis).
- CatBoost, Optuna — обучение модели и подбор гиперпараметров.
- MLflow — логирование экспериментов, упаковка и регистрация модели.
- PostgreSQL, MinIO, Docker Compose — инфраструктура проекта.

## Структура проекта

```text
OlistGuard_HW07/
├── common/             # подготовка исходного датасета
│   └── raw/            # CSV Olist (скачиваются отдельно)
└── hw07/
    ├── dvc_pipeline/   # этапы подготовки данных
    ├── feature_store/  # конфигурация и признаки Feast
    ├── training/       # обучение, PyFunc и регистрация модели
    ├── scripts/        # запуск и проверка пайплайна
    ├── tests/          # тесты
    ├── docker-compose.yml
    └── run_windows.ps1
```

## Запуск

1. Скачать [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
2. Поместить CSV-файлы в `common/raw/`: `olist_orders_dataset.csv`, `olist_customers_dataset.csv`, `olist_order_items_dataset.csv`, `olist_order_payments_dataset.csv`, `olist_products_dataset.csv`, `olist_sellers_dataset.csv`.
3. Запустить Docker Desktop в режиме Linux containers.
4. Из корня проекта выполнить в PowerShell:

```powershell
cd hw07
powershell -ExecutionPolicy Bypass -File .\run_windows.ps1 -Trials 5 -PushDvc
```

Все зависимости Python устанавливаются внутри Docker. `-Trials` задаёт число экспериментов Optuna, `-PushDvc` включает отправку данных в локальный MinIO.

MLflow: http://localhost:5000. MinIO: http://localhost:9001.

## Реализация

### DVC

Пайплайн состоит из этапов `preprocess` и `customer_features`. На первом этапе исходные таблицы Olist объединяются и формируются обучающая и тестовая выборки. На втором рассчитывается история заказов покупателей. Используется исходный алгоритм формирования учебной метки `is_fraud` из `common/prepare_fraud_dataset.py`. Метка является искусственной, поэтому оценка модели не характеризует обнаружение реального мошенничества.

### Feast

Offline Store — Parquet, Online Store — Redis. Для покупателя используется стабильный ключ `customer_unique_id`. В FeatureView `customer_activity_features` входят четыре признака:

- `prior_orders_last_7d` — число заказов за предыдущие 7 дней;
- `avg_payment_value` — средняя сумма предыдущих заказов;
- `max_installments_hist` — максимальное число платежей в рассрочку;
- `credit_card_ratio` — доля предыдущих заказов с оплатой кредитной картой.

При расчёте истории учитываются только заказы, сделанные строго раньше текущего заказа. Если истории нет, используются нулевые значения. Для обучения признаки присоединяются через `get_historical_features`. Проверка Online Store выполняется на исторических данных Olist.

### Optuna и MLflow

CatBoost обучается на 12 исходных признаках и 4 признаках Feast. Optuna подбирает `depth`, `learning_rate` и `l2_leaf_reg`. Для оценки параметров используется средний PR-AUC (average precision) на трёх фолдах StratifiedKFold. Seed — 42. Тестовая выборка отделена по времени и не используется для подбора параметров.

В эксперименте `olistguard_fraud_hpo` предусмотрены родительский run `optuna_study_master` и дочерние runs `trial_*`. После подбора параметров модель обучается на полном train и оценивается на test.

### Model Registry

Модель упаковывается в Custom PyFunc и возвращает вероятность мошенничества. Имя модели в Registry — `OlistGuard_FraudClassifier`, алиас — `Champion`.

## Результаты

Подготовка данных и `feast apply` выполнены:

| Выборка | Заказов | Fraud | Доля fraud |
| --- | ---: | ---: | ---: |
| Train | 44 890 | 1 578 | 3,52% |
| Test | 53 775 | 1 385 | 2,58% |

Сформировано 98 380 снимков клиентских признаков. Полный запуск обучения после исправления исторического объединения Feast пока не подтверждён. Итоговые PR-AUC, ROC-AUC, регистрация Champion, DVC push и результаты тестов требуют проверки после повторного запуска.

## Проверка

Из папки `hw07/` при запущенной инфраструктуре:

```powershell
docker compose --profile tools run --rm --no-deps runner dvc status
docker compose --profile tools run --rm --no-deps runner python -m pytest tests -v
docker compose --profile tools run --rm --no-deps runner python scripts/verify_online.py --no-materialize
```

Для остановки с сохранением томов:

```powershell
docker compose --profile tools down
```

Исходные CSV, сгенерированные Parquet, локальный кеш DVC и данные Docker не хранятся в Git. Данные можно восстановить из исходного датасета через DVC; локальный MinIO не является общедоступным удалённым хранилищем.
