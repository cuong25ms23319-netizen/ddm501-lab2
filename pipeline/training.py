"""
Model Training Stage for ML Pipeline.

This module handles:
- Model initialization
- Model training
- Cross-validation
- MLflow experiment tracking
"""

import inspect
import logging
import pickle
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mlflow
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema
from surprise import NMF, SVD, Dataset, KNNBasic, Reader
from surprise.model_selection import KFold, cross_validate

from pipeline.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_CONFIGS,
    MODELS_DIR,
    RANDOM_STATE,
)
from pipeline.serving import RatingModel

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Model Classes Registry
# =============================================================================
MODEL_CLASSES = {
    "svd": SVD,
    "nmf": NMF,
    "knn": KNNBasic,
}


def setup_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME
) -> None:
    """
    Setup MLflow tracking.
    
    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of the experiment
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    logger.info(f"MLflow configured: URI={tracking_uri}, Experiment={experiment_name}")


def get_model_class(model_type: str):
    """
    Get the model class for a given model type.

    Args:
        model_type: Type of model ('svd', 'nmf', 'knn')

    Returns:
        Model class from Surprise library

    Raises:
        ValueError: If model_type is not supported
    """
    if model_type not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported types: {list(MODEL_CLASSES.keys())}"
        )
    return MODEL_CLASSES[model_type]


def build_model(model_type: str, model_params: Dict[str, Any]) -> Tuple[Any, Dict]:
    """
    Create an untrained model with a fixed seed.

    Args:
        model_type: Type of model ('svd', 'nmf', 'knn')
        model_params: Hyperparameters

    Returns:
        Tuple of (model, parameters actually used)

    Raises:
        ValueError: If the type is unknown or does not accept a parameter.
            Surprise itself silently ignores some of them, such as n_factors
            for KNN.
    """
    model_class = get_model_class(model_type)
    accepted = {
        name
        for name, parameter in inspect.signature(model_class).parameters.items()
        if parameter.kind is not inspect.Parameter.VAR_KEYWORD
    }
    unknown = set(model_params) - accepted
    if unknown:
        raise ValueError(f"{model_type} does not accept: {sorted(unknown)}")

    params = dict(model_params)
    if "random_state" in accepted:  # KNN is deterministic
        params.setdefault("random_state", RANDOM_STATE)
    silent = {"verbose": False} if "verbose" in accepted else {}
    return model_class(**{**silent, **params}), params


def cross_validate_model(
    trainset: Any, model_type: str, model_params: Dict[str, Any], folds: int
) -> Dict[str, float]:
    """
    Cross-validate a configuration inside the training set.

    Models are selected with these metrics, so the test set stays unseen and
    gives an honest final measurement.

    Args:
        trainset: Surprise trainset object
        model_type: Type of model ('svd', 'nmf', 'knn')
        model_params: Hyperparameters
        folds: Number of folds

    Returns:
        Dictionary with cv_rmse_mean, cv_rmse_std, cv_mae_mean, cv_train_rmse_mean
    """
    ratings = pd.DataFrame(
        [
            (trainset.to_raw_uid(user), trainset.to_raw_iid(item), rating)
            for user, item, rating in trainset.all_ratings()
        ],
        columns=["user", "item", "rating"],
    )
    data = Dataset.load_from_df(ratings, Reader(rating_scale=trainset.rating_scale))
    model, _ = build_model(model_type, model_params)
    scores = cross_validate(
        model,
        data,
        measures=["RMSE", "MAE"],
        cv=KFold(n_splits=folds, random_state=RANDOM_STATE),
        return_train_measures=True,
    )
    return {
        "cv_rmse_mean": float(scores["test_rmse"].mean()),
        "cv_rmse_std": float(scores["test_rmse"].std()),
        "cv_mae_mean": float(scores["test_mae"].mean()),
        "cv_train_rmse_mean": float(scores["train_rmse"].mean()),
    }


def _log_model(model_path: Path) -> None:
    """Log the pickled model in MLflow format, so the registry can load it."""
    string_columns = [ColSpec("string", "user_id"), ColSpec("string", "movie_id")]
    mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=RatingModel(),
        artifacts={"surprise_model": str(model_path)},
        code_path=[str(Path(__file__).resolve().parent)],
        signature=ModelSignature(
            inputs=Schema(string_columns), outputs=Schema([ColSpec("double")])
        ),
        pip_requirements=[
            f"{name}=={version(name)}"
            for name in ("mlflow", "numpy", "pandas", "scikit-surprise", "matplotlib")
        ]
        + ["setuptools<81"],
    )


def train_model(
    trainset: Any,
    model_type: str = "svd",
    run_name: Optional[str] = None,
    tags: Optional[Dict[str, str]] = None,
    cv_folds: int = 0,
    **model_params,
) -> Tuple[Any, str]:
    """
    Train a recommendation model and log to MLflow.

    Parameters are checked before the run starts, so a typo leaves no failed
    run behind. An error during training marks the run as FAILED.

    Args:
        trainset: Surprise trainset object
        model_type: Type of model ('svd', 'nmf', 'knn')
        run_name: Optional name for the MLflow run
        tags: Optional tags for the MLflow run, such as the data version
        cv_folds: Also cross-validate with this many folds (0 = skip)
        **model_params: Model hyperparameters

    Returns:
        Tuple of (trained_model, run_id)

    Raises:
        ValueError: If the model type or a hyperparameter is not supported

    Example:
        model, run_id = train_model(
            trainset,
            model_type='svd',
            n_factors=100,
            n_epochs=20
        )
    """
    model, params = build_model(model_type, model_params)

    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        mlflow.log_param("model_type", model_type)
        for key, value in params.items():
            if isinstance(value, dict):  # sim_options -> sim_options.name, ...
                mlflow.log_params({f"{key}.{k}": v for k, v in value.items()})
            else:
                mlflow.log_param(key, value)

        if cv_folds:
            logger.info(f"Cross-validating {model_type} with {cv_folds} folds...")
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_metrics(
                cross_validate_model(trainset, model_type, params, cv_folds)
            )

        logger.info(f"Training {model_type} model...")
        started = time.perf_counter()
        model.fit(trainset)
        mlflow.log_metric("fit_seconds", time.perf_counter() - started)

        model_path = MODELS_DIR / f"model_{model_type}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        mlflow.log_artifact(str(model_path))
        _log_model(model_path)

        run_id = run.info.run_id
        logger.info(f"Training complete. Run ID: {run_id}")

    return model, run_id


def train_with_config(trainset: Any, config: Dict[str, Any]) -> Tuple[Any, str]:
    """
    Train model using a configuration dictionary.

    Args:
        trainset: Surprise trainset object
        config: Configuration dictionary with model_type and hyperparameters

    Returns:
        Tuple of (trained_model, run_id)

    Example:
        config = {"model_type": "svd", "n_factors": 100, "n_epochs": 20}
        model, run_id = train_with_config(trainset, config)
    """
    params = dict(config)
    model_type = params.pop("model_type")
    return train_model(trainset, model_type=model_type, **params)


# =============================================================================
# Helper functions (PROVIDED)
# =============================================================================
def get_default_params(model_type: str) -> Dict[str, Any]:
    """
    Get default parameters for a model type.
    
    Args:
        model_type: Type of model
        
    Returns:
        Dictionary of default parameters
    """
    return MODEL_CONFIGS.get(model_type, {})


def list_available_models() -> list:
    """
    List all available model types.
    
    Returns:
        List of model type names
    """
    return list(MODEL_CLASSES.keys())


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    from pipeline.data_ingestion import load_and_split
    
    print("Testing Training Module")
    print("=" * 50)
    
    # Setup MLflow
    setup_mlflow()
    
    # Load data
    trainset, testset, _ = load_and_split()
    
    model, run_id = train_model(
        trainset, model_type="svd", run_name="test_run", n_factors=50, n_epochs=10
    )
    print(f"Model trained. Run ID: {run_id}")

    print("\nAvailable models:", list_available_models())
    print("Default SVD params:", get_default_params("svd"))
