# Movie Rating Prediction: ML Pipeline and Experiment Tracking

DDM501 - Lab 2: ML Pipeline & Experiment Tracking

**Team members**

| Name | Student ID |
|---|---|
| Lê Lâm Vĩnh | 25MS23328 |
| Nguyễn Huy Cường | 25MS23319 |
| Nguyễn Đức Minh Khoa | 25MS23333 |

A reproducible training pipeline for the movie rating model of Lab 1. It compares SVD,
NMF and KNN models on MovieLens 100K, tracks every run in MLflow, versions models in the
MLflow registry, and retrains weekly with Airflow.

**Results: [experiment_report.md](experiment_report.md)**, nine experiments with analysis.

## How it works

```
load_data -> preprocess_data -> train_model -> evaluate_model -> decide_registration
                                                                   |            |
                                                          register_model  skip_registration
                                                                   |            |
                                                                   +-- cleanup -+
```

| Stage | Module | What it does |
|---|---|---|
| Ingestion | `pipeline/data_ingestion.py` | Downloads and splits the data, computes the data version |
| Preprocessing | `pipeline/preprocessing.py` | Validates the data; invalid data stops the pipeline |
| Training | `pipeline/training.py` | Cross-validates, trains, logs parameters and model |
| Evaluation | `pipeline/evaluation.py` | Test metrics, baseline and plots |
| Registry | `pipeline/registry.py` | Quality gate, versions and stages |

The same modules are used by the command line, the experiments and the Airflow DAG.

## Prerequisites

- Docker with Docker Compose, with about 4 GB of memory available
- Python 3.11 for the experiments and tests. The pinned versions do not install on 3.13+.

## Quick start

### 1. Start MLflow and Airflow

```bash
git clone https://github.com/cuong25ms23319-netizen/ddm501-lab2.git
cd ddm501-lab2
```

```bash
docker compose up -d --build --wait
```

The first build takes a few minutes. Then open:

- MLflow: <http://localhost:5050>. Not 5000, which macOS uses for AirPlay.
- Airflow: <http://localhost:8080>, user `admin`, password `admin`. For local use only.

To change ports or credentials, copy `.env.example` to `.env` and edit it.

### 2. Run the experiments

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m experiments.run_experiments
```

This takes about a minute and writes `experiment_report.md` and its charts. Add
`--register` to register the best run. In the MLflow UI, open the experiment
`hyperparameter-tuning`, select runs and click **Compare**.

### 3. Run the Airflow DAG

New DAGs start paused. Enable `movie_rating_training` in the UI, or:

```bash
docker compose exec airflow-scheduler airflow dags unpause movie_rating_training
```

Airflow then runs it once for the last full week, and every Sunday at 00:00 UTC. To run it
immediately:

```bash
docker compose exec airflow-scheduler airflow dags trigger movie_rating_training
```

### 4. Run the pipeline without Airflow (optional)

```bash
python -m pipeline.run_pipeline
python -m pipeline.run_pipeline --model-type svd --n-factors 50 --register
```

### Stop

```bash
docker compose down
```

Runs and models are kept. `docker compose down -v` also deletes the databases; then delete
the `mlruns/` folder too, because its files no longer belong to any run.

## Using a registered model

```python
import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://localhost:5050")
model = mlflow.pyfunc.load_model("models:/movie-rating-model/Production")
model.predict(pd.DataFrame({"user_id": ["196"], "movie_id": ["242"]}))
```

## What is tracked

| Type | Content |
|---|---|
| Parameters | Model type, all hyperparameters, seed, number of folds |
| Metrics | `cv_rmse_mean`, `cv_rmse_std`, `cv_mae_mean`, `cv_train_rmse_mean`, `rmse`, `mae`, `mse`, `mape`, `coverage`, `baseline_rmse`, `fit_seconds` |
| Artifacts | Model (pickle and MLflow format), two evaluation plots |
| Tags | Dataset name, SHA-256 of the data, Airflow run ID |

## Design decisions

- **Selection by cross-validation.** Models are ranked by 5-fold cross-validation inside
  the training set. The test set only reports the final quality.
- **Reproducible.** One seed controls the split, the folds and the model initialization.
  The same data and configuration give the same metrics.
- **Quality gate.** A model is registered only if its test RMSE is below 1.0 and below a
  baseline that uses only user and movie averages.
- **Promotion.** A new model replaces Production only if its cross-validated RMSE is lower
  by at least 0.001, or if the data changed. Otherwise it goes to Staging. The replaced
  version is archived, so there is one Production model.
- **Failures are visible.** Invalid data or parameters stop the run. Temporary files are
  removed even after a failure, and the DAG run is still marked as failed.
- **Airflow has its own image.** Airflow 2.8 and the local tools need different versions of
  some libraries, so `requirements.txt` does not include Airflow.

## Tests

```bash
pytest tests/ -v                    # everything, about 15 seconds
pytest tests/ -v -m "not slow"      # without the full pipeline run
```

No server is needed: tests use a temporary MLflow folder. The first run downloads the
dataset (about 5 MB). The DAG tests need Airflow, so they run in its container:

```bash
docker compose exec airflow-scheduler python -m pytest -p no:cacheprovider tests/test_dag.py
```

## Screenshots

**MLflow: experiments**

![MLflow experiments](docs/images/mlflow_experiments.png)

**MLflow: comparison of runs**

![MLflow comparison](docs/images/mlflow_compare.png)

![MLflow parameters and metrics](docs/images/mlflow_compare_metrics.png)

**MLflow: artifacts of a run**

![MLflow artifacts](docs/images/mlflow_artifacts.png)

**MLflow: model registry**

![MLflow registry](docs/images/mlflow_registry.png)

**Airflow: completed DAG run**

![Airflow DAG](docs/images/airflow_dag.png)

## Where to find each requirement

| Requirement | Where |
|---|---|
| Modular pipeline | `pipeline/`, one module per stage |
| Reproducible execution | `RANDOM_STATE` in `pipeline/config.py`, `test_training_is_reproducible` |
| Error handling | `require_valid_data()`, `build_model()`, quality gate, DAG cleanup |
| MLflow setup | `docker-compose.yml`, `setup_mlflow()` in `pipeline/training.py` |
| Parameters, metrics, artifacts | `train_model()`, `evaluate_model()`, screenshots above |
| Model registry | `pipeline/registry.py`, screenshot above |
| Airflow DAG and weekly schedule | `dags/ml_training_dag.py`, `tests/test_dag.py`, screenshot above |
| At least 5 experiments with analysis | [experiment_report.md](experiment_report.md), nine experiments |

## Project structure

```
├── pipeline/               # Pipeline stages, see the table above
│   ├── config.py           # Paths, hyperparameters, promotion rules
│   ├── serving.py          # MLflow wrapper for Surprise models
│   └── run_pipeline.py     # Command line runner
├── dags/ml_training_dag.py # Airflow DAG
├── experiments/
│   ├── run_experiments.py  # Runs the experiments and writes the report
│   └── analysis.md         # Written analysis, included in the report
├── scripts/setup_mlflow.py # Checks the connection to MLflow
├── tests/
├── docs/images/            # Charts and screenshots
├── experiment_report.md
├── docker-compose.yml
├── Dockerfile.airflow
├── requirements-ml.txt     # Pipeline dependencies (local and Airflow)
└── requirements.txt        # The same, plus test tools
```

## Troubleshooting

- **Port already in use:** set `MLFLOW_PORT` or `AIRFLOW_PORT` in `.env`. If you change the
  MLflow port, also run `export MLFLOW_TRACKING_URI=http://localhost:<port>`.
- **`airflow-init` failed:** see `docker compose logs airflow-init`.

Dataset: F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and Context*,
ACM TiiS 5(4), 2015. <https://grouplens.org/datasets/movielens/100k/>
