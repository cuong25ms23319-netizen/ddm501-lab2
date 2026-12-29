"""
Airflow DAG for ML Training Pipeline.

This DAG orchestrates the movie rating prediction training pipeline:
1. Load Data
2. Preprocess Data
3. Train Model
4. Evaluate Model
5. Register Model (only if it passes the quality gate)
6. Cleanup (always, also after a failure)

Tasks exchange small values through XCom. Datasets and models are written to a
temporary folder of the run, which all tasks share because LocalExecutor runs
them in the scheduler container.

Usage:
    docker compose up -d --build
    Access Airflow UI at http://localhost:8080
"""

import os
import pickle
import shutil
import sys
import tempfile
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

# =============================================================================
# Default Arguments
# =============================================================================
default_args = {
    'owner': 'mlops-team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# =============================================================================
# DAG Definition
# =============================================================================
dag = DAG(
    'movie_rating_training',
    default_args=default_args,
    description='ML Training Pipeline for Movie Rating Prediction',
    schedule='@weekly',  # Every Sunday at 00:00 UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,  # Do not run for past weeks
    max_active_runs=1,
    tags=['ml', 'training', 'movie-rating'],
)


# =============================================================================
# Task Functions
# =============================================================================

# The pipeline modules are imported inside the tasks: the scheduler parses this
# file every few seconds, and importing them each time would slow it down.

def save(folder, name, value):
    """Store a value for the next tasks."""
    with open(os.path.join(folder, f'{name}.pkl'), 'wb') as f:
        pickle.dump(value, f)


def load(context, name):
    """Read a value stored by a previous task of the same DAG run."""
    folder = context['ti'].xcom_pull(task_ids='load_data', key='data_path')
    with open(os.path.join(folder, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


def load_data_task(**context):
    """
    Task 1: Load the dataset and split it into train and test sets.

    Pushes data_path (temporary folder of this DAG run) and data_stats.
    """
    from pipeline.data_ingestion import load_and_split

    trainset, testset, stats = load_and_split()

    # A new folder for every attempt, so runs cannot overwrite each other
    folder = tempfile.mkdtemp(prefix='airflow_ml_pipeline_')
    context['ti'].xcom_push(key='data_path', value=folder)
    save(folder, 'trainset', trainset)
    save(folder, 'testset', testset)

    stats['rating_scale'] = list(stats['rating_scale'])
    context['ti'].xcom_push(key='data_stats', value=stats)
    return f"Data loaded: {stats['n_ratings']} ratings"


def preprocess_data_task(**context):
    """
    Task 2: Validate and describe the data.

    Pushes preprocess_report. Invalid data fails the DAG run at once, without
    retries, because trying again would give the same result.
    """
    from pipeline.preprocessing import preprocess_data, require_valid_data

    report = preprocess_data(load(context, 'trainset'), load(context, 'testset'))
    context['ti'].xcom_push(key='preprocess_report', value=report)
    try:
        require_valid_data(report)
    except ValueError as e:
        raise AirflowFailException(str(e))
    return "Preprocessing complete"


def train_model_task(**context):
    """
    Task 3: Train the default model with MLflow tracking.

    Pushes run_id, the MLflow run used by the next tasks.
    """
    from pipeline.config import CV_FOLDS, DATASET_NAME, DEFAULT_MODEL_TYPE
    from pipeline.training import get_default_params, setup_mlflow, train_model

    stats = context['ti'].xcom_pull(task_ids='load_data', key='data_stats')
    setup_mlflow()
    model, run_id = train_model(
        load(context, 'trainset'),
        model_type=DEFAULT_MODEL_TYPE,
        run_name=f"airflow_run_{context['ds']}",
        tags={
            'dataset': DATASET_NAME,
            'data_version': stats['data_version'],
            'airflow_run_id': context['run_id'],
        },
        cv_folds=CV_FOLDS,
        **get_default_params(DEFAULT_MODEL_TYPE),
    )
    folder = context['ti'].xcom_pull(task_ids='load_data', key='data_path')
    save(folder, 'model', model)
    context['ti'].xcom_push(key='run_id', value=run_id)
    return f"Model trained. Run ID: {run_id}"


def evaluate_model_task(**context):
    """
    Task 4: Evaluate the trained model on the test set.

    Pushes metrics.
    """
    from pipeline.evaluation import evaluate_model
    from pipeline.training import setup_mlflow

    setup_mlflow()
    run_id = context['ti'].xcom_pull(task_ids='train_model', key='run_id')
    metrics = evaluate_model(load(context, 'model'), load(context, 'testset'), run_id)
    context['ti'].xcom_push(key='metrics', value=metrics)
    return f"Evaluation complete. RMSE: {metrics['rmse']:.4f}"


def decide_registration(**context):
    """
    Branch task: Decide whether to register model based on performance.

    Returns 'register_model' if the model passes the quality gate (RMSE below
    1.0 and below the baseline), otherwise 'skip_registration'.
    """
    from pipeline.registry import passes_quality_gate

    metrics = context['ti'].xcom_pull(task_ids='evaluate_model', key='metrics')
    return 'register_model' if passes_quality_gate(metrics) else 'skip_registration'


def register_model_task(**context):
    """
    Task 5: Register the model trained in this DAG run.

    It goes to Production only if it is better than the current Production model,
    otherwise to Staging.
    """
    from pipeline.registry import register_best_model

    run_id = context['ti'].xcom_pull(task_ids='train_model', key='run_id')
    result = register_best_model(run_id=run_id)
    print(
        f"{result['model_name']} v{result['version']} is in {result['stage']}: "
        f"{result['reason']}"
    )
    return result


def cleanup_task(**context):
    """
    Final task: Delete the temporary folder of this DAG run.
    """
    folder = context['ti'].xcom_pull(task_ids='load_data', key='data_path')
    if folder:
        shutil.rmtree(folder, ignore_errors=True)
        print(f"Cleaned up: {folder}")
    return "Cleanup complete"


# =============================================================================
# Task Definitions
# =============================================================================

# Task 1: Load Data
t_load_data = PythonOperator(
    task_id='load_data',
    python_callable=load_data_task,
    dag=dag,
)

# Task 2: Preprocess Data
t_preprocess = PythonOperator(
    task_id='preprocess_data',
    python_callable=preprocess_data_task,
    dag=dag,
)

# Task 3: Train Model
t_train = PythonOperator(
    task_id='train_model',
    python_callable=train_model_task,
    dag=dag,
)

# Task 4: Evaluate Model
t_evaluate = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model_task,
    dag=dag,
)

# Task 5: Branch - Decide Registration
t_decide = BranchPythonOperator(
    task_id='decide_registration',
    python_callable=decide_registration,
    dag=dag,
)

# Task 6a: Register Model
t_register = PythonOperator(
    task_id='register_model',
    python_callable=register_model_task,
    dag=dag,
)

# Task 6b: Skip Registration
t_skip = EmptyOperator(
    task_id='skip_registration',
    dag=dag,
)

# Task 7: Cleanup
t_cleanup = PythonOperator(
    task_id='cleanup',
    python_callable=cleanup_task,
    dag=dag,
)


# =============================================================================
# Task Dependencies
# =============================================================================
# load_data -> preprocess -> train -> evaluate -> decide -> [register OR skip] -> cleanup

t_load_data >> t_preprocess >> t_train >> t_evaluate >> t_decide
t_decide >> [t_register, t_skip]
[t_register, t_skip] >> t_cleanup

# A teardown runs even if a task in between failed, and does not hide that
# failure: the DAG run is still marked as failed.
t_cleanup.as_teardown(setups=t_load_data)
