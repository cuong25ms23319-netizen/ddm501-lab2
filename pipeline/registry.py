"""
Model Registry Stage for ML Pipeline.

This module handles:
- Finding the best model from experiments
- Registering models to MLflow Model Registry
- Managing model versions and stages

Promotion rules are described in register_best_model().
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from pipeline.config import (
    MAX_RMSE,
    MIN_IMPROVEMENT,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_client() -> MlflowClient:
    """
    Get a client for the configured tracking server.

    Without this, a process that never called setup_mlflow() would silently use
    an empty ./mlruns folder.
    """
    if not mlflow.is_tracking_uri_set():
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient()


def _describe_run(run: Any) -> Dict[str, Any]:
    """Convert an MLflow run to the dictionary used in this module."""
    return {
        "run_id": run.info.run_id,
        "metrics": run.data.metrics,
        "params": run.data.params,
        "tags": run.data.tags,
        "artifact_uri": run.info.artifact_uri,
    }


def find_best_run(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    metric: str = "rmse",
    ascending: bool = True
) -> Dict[str, Any]:
    """
    Find the best run from an experiment based on a metric.

    Args:
        experiment_name: Name of the MLflow experiment
        metric: Metric to optimize (default: 'rmse')
        ascending: If True, lower is better (default: True for RMSE)

    Returns:
        Dictionary with 'run_id', 'metrics', 'params', 'tags' and 'artifact_uri'

    Raises:
        ValueError: If the experiment does not exist, or has no finished run
            with this metric

    Example:
        best = find_best_run(metric='rmse', ascending=True)
        print(f"Best RMSE: {best['metrics']['rmse']}")
    """
    client = get_client()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")

    order = "ASC" if ascending else "DESC"
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} {order}"],
        max_results=1,
    )
    # Runs without the metric are sorted last
    if not runs or metric not in runs[0].data.metrics:
        raise ValueError(
            f"No finished run with metric '{metric}' in experiment '{experiment_name}'"
        )
    return _describe_run(runs[0])


def register_model(
    run_id: str,
    model_name: str,
    artifact_path: str = "model"
) -> str:
    """
    Register a model from an MLflow run to the Model Registry.

    A run is registered only once: calling this again returns the same version.

    Args:
        run_id: MLflow run ID containing the model
        model_name: Name for the registered model
        artifact_path: Path to the model artifact within the run

    Returns:
        Version number of the registered model (as string)

    Example:
        version = register_model(run_id, "movie-rating-model")
        print(f"Registered model version: {version}")
    """
    for existing in get_client().search_model_versions(f"run_id = '{run_id}'"):
        if existing.name == model_name:
            logger.info(f"Run already registered: {model_name} v{existing.version}")
            return str(existing.version)

    model_uri = f"runs:/{run_id}/{artifact_path}"
    logger.info(f"Registering model from {model_uri} as '{model_name}'")
    result = mlflow.register_model(model_uri, model_name)
    logger.info(f"Model registered: {model_name} version {result.version}")
    return str(result.version)


def transition_model_stage(
    model_name: str,
    version: str,
    stage: str = "Production"
) -> None:
    """
    Transition a model version to a new stage.

    Moving a version to Production archives the version that was there, so there
    is only one Production model.

    Args:
        model_name: Name of the registered model
        version: Version number to transition
        stage: Target stage ('None', 'Staging', 'Production' or 'Archived')

    Example:
        transition_model_stage("movie-rating-model", "1", "Production")
    """
    get_client().transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=(stage == "Production"),
    )
    logger.info(f"Model {model_name} v{version} is now in {stage}")


def passes_quality_gate(metrics: Optional[Dict[str, float]]) -> bool:
    """
    Check whether a model is good enough to be registered.

    Args:
        metrics: Metrics returned by evaluate_model()

    Returns:
        True if RMSE is below MAX_RMSE and below the RMSE of the baseline
    """
    rmse = (metrics or {}).get("rmse", float("inf"))
    return rmse < min(MAX_RMSE, (metrics or {}).get("baseline_rmse", float("inf")))


def should_promote(
    candidate: Dict[str, Any], production: Optional[Dict[str, Any]]
) -> Tuple[bool, str]:
    """
    Decide whether a run should replace the run in Production.

    Args:
        candidate: Run information, as returned by find_best_run()
        production: The same for the current Production run, or None

    Returns:
        Tuple of (decision, reason)
    """
    if production is None:
        return True, "no Production model yet"
    if candidate["run_id"] == production["run_id"]:
        return True, "already in Production"
    if candidate["tags"].get("data_version") != production["tags"].get("data_version"):
        return True, "trained on different data, so metrics are not comparable"

    # Prefer cross-validation. Use the test RMSE if one of the runs has none.
    metric = "cv_rmse_mean"
    if not all(metric in run["metrics"] for run in (candidate, production)):
        metric = "rmse"
    new, current = candidate["metrics"][metric], production["metrics"][metric]
    decision = current - new >= MIN_IMPROVEMENT
    verdict = "better than" if decision else "not clearly better than"
    return decision, f"{metric} {new:.4f} is {verdict} Production ({current:.4f})"


def register_best_model(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    model_name: str = REGISTERED_MODEL_NAME,
    metric: str = "rmse",
    stage: str = "Production",
    run_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Register a model and, if it deserves it, move it to the requested stage.

    1. Take the given run, or find the best one of the experiment
    2. Refuse it if it does not pass the quality gate
    3. Register it (once per run)
    4. For Production, compare it with the current Production model. If it is not
       clearly better it goes to Staging instead, see should_promote()

    Args:
        experiment_name: Name of the MLflow experiment
        model_name: Name for the registered model
        metric: Metric used to find the best run (default: 'rmse')
        stage: Stage to transition to (default: 'Production')
        run_id: Register this run instead of searching for the best one

    Returns:
        Dictionary with 'run_id', 'model_name', 'version', 'metrics', 'reason'
        and 'stage' (where the model really is)

    Raises:
        ValueError: If there is no suitable run, or it fails the quality gate

    Example:
        result = register_best_model()
        print(f"Registered {result['model_name']} v{result['version']}")
    """
    client = get_client()
    if run_id is None:
        run = find_best_run(experiment_name, metric, ascending=True)
    else:
        run = _describe_run(client.get_run(run_id))

    if not passes_quality_gate(run["metrics"]):
        raise ValueError(f"Run {run['run_id']} does not pass the quality gate")

    reason = "requested stage"
    if stage == "Production":
        current = get_production_model(model_name)
        production = _describe_run(client.get_run(current["run_id"])) if current else None
        promote, reason = should_promote(run, production)
        if not promote:
            stage = "Staging"

    version = register_model(run["run_id"], model_name)
    transition_model_stage(model_name, version, stage)
    logger.info(f"{model_name} v{version} -> {stage}: {reason}")

    return {
        "run_id": run["run_id"],
        "model_name": model_name,
        "version": version,
        "stage": stage,
        "metrics": run["metrics"],
        "reason": reason,
    }


# =============================================================================
# Helper Functions (PROVIDED)
# =============================================================================
def list_registered_models() -> List[Dict[str, Any]]:
    """
    List all registered models.
    
    Returns:
        List of model information dictionaries
    """
    client = get_client()
    models = client.search_registered_models()
    
    return [
        {
            "name": model.name,
            "latest_versions": [
                {
                    "version": v.version,
                    "stage": v.current_stage,
                    "run_id": v.run_id,
                }
                for v in model.latest_versions
            ]
        }
        for model in models
    ]


def get_production_model(model_name: str) -> Optional[Dict[str, Any]]:
    """
    Get the current production version of a model.
    
    Args:
        model_name: Name of the registered model
        
    Returns:
        Dictionary with model info or None if not found
    """
    client = get_client()
    
    try:
        versions = client.get_latest_versions(model_name, stages=["Production"])
    except MlflowException as e:
        # Only "not registered yet" means None. Hiding a connection error here
        # would make any new model look like the first one.
        if e.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return None

    if not versions:
        return None
    v = versions[0]
    return {
        "name": model_name,
        "version": v.version,
        "stage": v.current_stage,
        "run_id": v.run_id,
    }


def compare_runs(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    metric: str = "rmse",
    top_n: int = 5
) -> List[Dict[str, Any]]:
    """
    Get top N runs from an experiment.
    
    Args:
        experiment_name: Name of the experiment
        metric: Metric to sort by
        top_n: Number of runs to return
        
    Returns:
        List of run information sorted by metric
    """
    client = get_client()
    experiment = client.get_experiment_by_name(experiment_name)
    
    if experiment is None:
        return []
    
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} ASC"],
        max_results=top_n
    )
    
    return [
        {
            "run_id": run.info.run_id,
            "metrics": run.data.metrics,
            "params": run.data.params,
        }
        for run in runs
        if metric in run.data.metrics
    ]


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    print("Testing Registry Module")
    print("=" * 50)
    
    print("\nRegistered models:", list_registered_models())
    print("Production:", get_production_model(REGISTERED_MODEL_NAME))
