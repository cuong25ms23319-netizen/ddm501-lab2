"""
Model Evaluation Stage for ML Pipeline.

This module handles:
- Making predictions on test data
- Calculating evaluation metrics
- Logging metrics to MLflow
- Creating evaluation visualizations
"""

import logging
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")  # No display in Airflow; must run before pyplot is imported
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from surprise import BaselineOnly, accuracy

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_model(
    model: Any,
    testset: List,
    run_id: str,
    log_to_mlflow: bool = True
) -> Dict[str, float]:
    """
    Evaluate model and log metrics to MLflow.

    Args:
        model: Trained Surprise model
        testset: Test set as list of (user, item, rating) tuples
        run_id: MLflow run ID to log metrics to
        log_to_mlflow: Whether to log metrics to MLflow

    Returns:
        Dictionary with 'rmse', 'mae', 'baseline_rmse' and the metrics of
        calculate_additional_metrics()

    Raises:
        ValueError: If testset is empty

    Example:
        metrics = evaluate_model(model, testset, run_id)
        print(f"RMSE: {metrics['rmse']:.4f}")
    """
    if not testset:
        raise ValueError("Cannot evaluate on an empty test set")

    logger.info("Evaluating model...")
    predictions = model.test(testset)
    metrics = {
        "rmse": float(accuracy.rmse(predictions, verbose=False)),
        "mae": float(accuracy.mae(predictions, verbose=False)),
        "baseline_rmse": calculate_baseline_rmse(model.trainset, testset),
        **calculate_additional_metrics(predictions),
    }

    if log_to_mlflow:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
            for name, create_plot in (
                ("prediction_distribution.png", create_prediction_distribution_plot),
                ("error_by_rating.png", create_error_by_rating_plot),
            ):
                fig = create_plot(predictions)
                mlflow.log_figure(fig, name)
                plt.close(fig)

    logger.info(
        f"Evaluation complete. RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, "
        f"baseline RMSE={metrics['baseline_rmse']:.4f}"
    )
    return metrics


def calculate_baseline_rmse(trainset: Any, testset: List) -> float:
    """
    RMSE of a model that only knows user and movie averages.

    A recommender that does not beat this has learned nothing about taste.

    Args:
        trainset: Surprise trainset object
        testset: Test set as list of (user, item, rating) tuples

    Returns:
        RMSE of the baseline
    """
    baseline = BaselineOnly(verbose=False).fit(trainset)
    return float(accuracy.rmse(baseline.test(testset), verbose=False))


def calculate_additional_metrics(predictions: List) -> Dict[str, float]:
    """
    Calculate additional evaluation metrics beyond RMSE and MAE.

    Args:
        predictions: List of Surprise Prediction objects

    Returns:
        Dictionary with:
        - mse: Mean Squared Error
        - mape: Mean Absolute Percentage Error over non-zero ratings (left out
          if every rating is zero)
        - coverage: Percentage of pairs the model could really predict. For the
          others Surprise returns the global mean.
        - n_predictions: Number of predictions

    Raises:
        ValueError: If predictions is empty
    """
    if not predictions:
        raise ValueError("No predictions to evaluate")

    actuals = np.array([pred.r_ui for pred in predictions], dtype=float)
    estimated = np.array([pred.est for pred in predictions], dtype=float)
    possible = [not pred.details.get("was_impossible", False) for pred in predictions]

    metrics = {
        "mse": float(np.mean((actuals - estimated) ** 2)),
        "coverage": float(np.mean(possible) * 100),
        "n_predictions": len(predictions),
    }
    non_zero = actuals != 0
    if non_zero.any():
        errors = np.abs((actuals - estimated)[non_zero] / actuals[non_zero])
        metrics["mape"] = float(errors.mean() * 100)
    return metrics


# =============================================================================
# Visualization Functions (PROVIDED)
# =============================================================================
def create_prediction_distribution_plot(predictions: List) -> plt.Figure:
    """
    Create a plot showing prediction vs actual rating distribution.
    
    Args:
        predictions: List of Surprise Prediction objects
        
    Returns:
        Matplotlib figure
    """
    actuals = [pred.r_ui for pred in predictions]
    estimated = [pred.est for pred in predictions]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot 1: Scatter plot of actual vs predicted
    axes[0].scatter(actuals, estimated, alpha=0.1, s=1)
    axes[0].plot([1, 5], [1, 5], 'r--', label='Perfect prediction')
    axes[0].set_xlabel('Actual Rating')
    axes[0].set_ylabel('Predicted Rating')
    axes[0].set_title('Actual vs Predicted Ratings')
    axes[0].legend()
    
    # Plot 2: Distribution of actual ratings
    axes[1].hist(actuals, bins=20, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Rating')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Actual Ratings')
    
    # Plot 3: Distribution of prediction errors
    errors = np.array(estimated) - np.array(actuals)
    axes[2].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[2].axvline(x=0, color='r', linestyle='--')
    axes[2].set_xlabel('Prediction Error')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Distribution of Prediction Errors')
    
    plt.tight_layout()
    return fig


def create_error_by_rating_plot(predictions: List) -> plt.Figure:
    """
    Create a plot showing error distribution by actual rating.
    
    Args:
        predictions: List of Surprise Prediction objects
        
    Returns:
        Matplotlib figure
    """
    # Group predictions by actual rating
    rating_groups = {}
    for pred in predictions:
        rating = round(pred.r_ui)
        if rating not in rating_groups:
            rating_groups[rating] = []
        rating_groups[rating].append(pred.est - pred.r_ui)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ratings = sorted(rating_groups.keys())
    positions = range(len(ratings))
    
    bp = ax.boxplot(
        [rating_groups[r] for r in ratings],
        positions=positions,
        widths=0.6
    )
    
    ax.set_xticklabels([str(r) for r in ratings])
    ax.set_xlabel('Actual Rating')
    ax.set_ylabel('Prediction Error')
    ax.set_title('Prediction Error by Actual Rating')
    ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    return fig


def save_evaluation_report(metrics: Dict, filepath: str) -> None:
    """
    Save evaluation metrics to a text file.
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save the report
    """
    with open(filepath, 'w') as f:
        f.write("Model Evaluation Report\n")
        f.write("=" * 40 + "\n\n")
        
        for name, value in metrics.items():
            if isinstance(value, float):
                f.write(f"{name}: {value:.4f}\n")
            else:
                f.write(f"{name}: {value}\n")
    
    logger.info(f"Evaluation report saved to {filepath}")


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    print("Testing Evaluation Module")
    print("=" * 50)
    
    from pipeline.data_ingestion import load_and_split
    from pipeline.training import setup_mlflow, train_model

    setup_mlflow()
    trainset, testset, _ = load_and_split()
    model, run_id = train_model(trainset, model_type="svd", n_factors=50)
    print(f"Metrics: {evaluate_model(model, testset, run_id)}")
