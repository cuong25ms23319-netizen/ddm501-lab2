"""
Experiment Runner - Run multiple experiments for hyperparameter tuning.

This script:
1. Runs every configuration of EXPERIMENT_CONFIGS and logs it to MLflow
2. Repeats the best ones with other random seeds, to see how much is noise
3. Writes experiment_report.md, with charts in docs/images/
4. With --register, registers the best run in the Model Registry

Configurations are ranked by cross-validation on the training set. The test set
is only used to report the final quality.

Usage:
    python -m experiments.run_experiments
    python -m experiments.run_experiments --register
"""

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlflow
import numpy as np

from pipeline.config import (
    BASE_DIR,
    CV_FOLDS,
    DATASET_NAME,
    EXPERIMENT_CONFIGS,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    TEST_SIZE,
    TUNING_EXPERIMENT_NAME,
)
from pipeline.data_ingestion import get_data_version, load_and_split
from pipeline.evaluation import evaluate_model
from pipeline.registry import compare_runs, register_best_model
from pipeline.training import cross_validate_model, setup_mlflow, train_model

import matplotlib.pyplot as plt  # After pipeline.evaluation, which sets the backend

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

SELECTION_METRIC = "cv_rmse_mean"
STABILITY_SEEDS = (0, 1, 2, 3, 4)
REPORT_PATH = BASE_DIR / "experiment_report.md"
ANALYSIS_PATH = BASE_DIR / "experiments" / "analysis.md"
IMAGES_DIR = BASE_DIR / "docs" / "images"


def describe_config(config: Dict[str, Any]) -> str:
    """
    Build a short unique name, for example "svd n_factors=50 n_epochs=20".

    Args:
        config: Configuration dictionary with model_type and hyperparameters

    Returns:
        Name used for MLflow runs, tables and charts
    """
    parts = [config["model_type"]]
    for key, value in config.items():
        if key == "sim_options":
            parts.append(value["name"])
        elif key != "model_type":
            parts.append(f"{key}={value}")
    return " ".join(parts)


def run_single_experiment(
    trainset: Any,
    testset: Any,
    config: Dict[str, Any],
    experiment_name: str = TUNING_EXPERIMENT_NAME
) -> Dict[str, Any]:
    """
    Run a single experiment with the given configuration.

    Args:
        trainset: Training data
        testset: Test data
        config: Configuration dictionary with model_type and hyperparameters
        experiment_name: Name of the MLflow experiment

    Returns:
        Dictionary with 'config', 'run_id' and 'metrics' (test metrics and
        cross-validation metrics)
    """
    mlflow.set_experiment(experiment_name)

    params = dict(config)
    model_type = params.pop("model_type")
    model, run_id = train_model(
        trainset,
        model_type=model_type,
        run_name=describe_config(config),
        tags={"dataset": DATASET_NAME, "data_version": get_data_version()},
        cv_folds=CV_FOLDS,
        **params,
    )
    evaluate_model(model, testset, run_id)

    # Read back from MLflow, so the report shows exactly what was logged
    metrics = mlflow.get_run(run_id).data.metrics
    return {"config": config, "run_id": run_id, "metrics": metrics}


def run_all_experiments(
    configs: List[Dict[str, Any]] = EXPERIMENT_CONFIGS,
    experiment_name: str = TUNING_EXPERIMENT_NAME
) -> List[Dict[str, Any]]:
    """
    Run all experiments defined in configs.

    A failed experiment is recorded and does not stop the others.

    Args:
        configs: List of configuration dictionaries
        experiment_name: Name of the MLflow experiment

    Returns:
        List of experiment results. Failed ones have 'error' instead of 'metrics'.
    """
    trainset, testset, _ = load_and_split()

    results = []
    for i, config in enumerate(configs, 1):
        logger.info(f"Experiment {i}/{len(configs)}: {describe_config(config)}")
        try:
            result = run_single_experiment(trainset, testset, config, experiment_name)
            logger.info(f"  CV RMSE: {result['metrics'][SELECTION_METRIC]:.4f}")
        except Exception as e:
            logger.exception("  Experiment failed")
            result = {"config": config, "error": str(e)}
        results.append(result)
    return results


def rank_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Keep the successful results, best first.

    Args:
        results: List of experiment results

    Returns:
        Successful results sorted by cross-validated RMSE
    """
    successful = [r for r in results if "metrics" in r]
    return sorted(successful, key=lambda r: r["metrics"][SELECTION_METRIC])


def measure_seed_stability(configs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Cross-validate configurations again with several random seeds.

    Only the initialization of the model changes; the folds stay the same.

    Args:
        configs: Configurations of models that accept random_state

    Returns:
        List of {'config': dict, 'cv_rmse': list of floats, one per seed}
    """
    trainset, _, _ = load_and_split()
    output = []
    for config in configs:
        params = dict(config)
        model_type = params.pop("model_type")
        scores = [
            cross_validate_model(
                trainset, model_type, {**params, "random_state": seed}, CV_FOLDS
            )[SELECTION_METRIC]
            for seed in STABILITY_SEEDS
        ]
        output.append({"config": config, "cv_rmse": scores})
    return output


def create_charts(ranked: List[Dict[str, Any]], images_dir: Path = IMAGES_DIR) -> None:
    """
    Draw the two charts of the report.

    Args:
        ranked: Successful results, best first
        images_dir: Folder for the PNG files
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    names = [describe_config(r["config"]) for r in ranked]
    rows = np.arange(len(ranked))
    metrics = [r["metrics"] for r in ranked]
    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#9c9c9c"

    def new_axes(title):
        fig, ax = plt.subplots(figsize=(9, 0.45 * len(ranked) + 1.8))
        ax.set_yticks(rows, names)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", color=ink, pad=28)
        ax.grid(axis="x", color="#e1e0d9", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        return fig, ax

    fig, ax = new_axes("Cross-validated RMSE by configuration (lower is better)")
    values = [m["cv_rmse_mean"] for m in metrics]
    ax.errorbar(
        values, rows, xerr=[m["cv_rmse_std"] for m in metrics],
        fmt="o", color=blue, markersize=8, linewidth=2,
    )
    for row, metric in zip(rows, metrics):
        ax.annotate(
            f"{metric['cv_rmse_mean']:.4f}",
            (metric["cv_rmse_mean"] + metric["cv_rmse_std"], row),
            xytext=(8, 0), textcoords="offset points", va="center", color=ink,
        )
    ax.margins(x=0.12)
    ax.set_xlabel("RMSE, mean of 5 folds. Lines show ±1 standard deviation.")
    fig.savefig(images_dir / "experiments_cv_rmse.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = new_axes("Overfitting: RMSE on data seen and not seen in training")
    train = [m["cv_train_rmse_mean"] for m in metrics]
    ax.hlines(rows, train, values, color=muted, linewidth=2, zorder=1)
    ax.scatter(train, rows, s=64, color=orange, label="Seen (training folds)", zorder=2)
    ax.scatter(values, rows, s=64, color=blue, label="Not seen (validation folds)", zorder=2)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    ax.set_xlabel("RMSE, mean of 5 folds. A longer line means more overfitting.")
    fig.savefig(images_dir / "experiments_overfitting.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_experiment_report(
    results: List[Dict[str, Any]],
    output_path: str = str(REPORT_PATH),
    stability: Optional[List[Dict[str, Any]]] = None
) -> str:
    """
    Generate a markdown report from experiment results.

    Numbers come from the runs. The interpretation is written by hand in
    experiments/analysis.md and appended, so running this again keeps it.

    Args:
        results: List of experiment results
        output_path: Path to save the report
        stability: Optional output of measure_seed_stability()

    Returns:
        Report content as string
    """
    ranked = rank_results(results)
    failed = [r for r in results if "error" in r]
    report = [
        "# Experiment Report",
        "",
        f"Generated by `experiments/run_experiments.py` on "
        f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.",
        "",
        "## Setup",
        "",
        f"- Dataset: {DATASET_NAME}, SHA-256 of the ratings file `{get_data_version()}`",
        f"- Split: {1 - TEST_SIZE:.0%} training, {TEST_SIZE:.0%} test, seed {RANDOM_STATE}",
        f"- Selection: {CV_FOLDS}-fold cross-validation inside the training set",
        "- Test set: used once per model, to report quality, never to choose",
        f"- MLflow experiment: `{TUNING_EXPERIMENT_NAME}`",
        f"- Experiments: {len(results)} run, {len(ranked)} successful, {len(failed)} failed",
        "",
        "## Results",
        "",
        "Best first, by cross-validated (CV) RMSE. Lower is better.",
        "",
        "| # | Configuration | CV RMSE | ± std | CV MAE | Test RMSE | Test MAE | Fit time (s) | Run ID |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, result in enumerate(ranked, 1):
        m = result["metrics"]
        report.append(
            f"| {i} | {describe_config(result['config'])} | {m['cv_rmse_mean']:.4f} "
            f"| {m['cv_rmse_std']:.4f} | {m['cv_mae_mean']:.4f} | {m['rmse']:.4f} "
            f"| {m['mae']:.4f} | {m['fit_seconds']:.2f} | `{result['run_id'][:8]}` |"
        )
    if ranked:
        report += [
            "",
            f"For comparison, a baseline that only uses user and movie averages has a "
            f"test RMSE of {ranked[0]['metrics']['baseline_rmse']:.4f}.",
        ]
    for result in failed:
        report.append(f"\nFailed: {describe_config(result['config'])}: {result['error']}")

    if ranked:
        report += [
            "",
            "![Cross-validated RMSE](docs/images/experiments_cv_rmse.png)",
            "",
            "![Overfitting](docs/images/experiments_overfitting.png)",
        ]
    if stability:
        report += [
            "",
            "## Effect of the random seed",
            "",
            f"The leading configurations, cross-validated with {len(STABILITY_SEEDS)} "
            "other seeds for the model initialization.",
            "",
            "| Configuration | Mean CV RMSE | Lowest | Highest |",
            "|---|---|---|---|",
        ]
        for item in stability:
            scores = item["cv_rmse"]
            report.append(
                f"| {describe_config(item['config'])} | {np.mean(scores):.4f} "
                f"| {min(scores):.4f} | {max(scores):.4f} |"
            )
    if ranked:
        best = ranked[0]
        report += [
            "",
            "## Best model",
            "",
            f"- Configuration: {describe_config(best['config'])}",
            f"- CV RMSE: {best['metrics']['cv_rmse_mean']:.4f}",
            f"- Test RMSE: {best['metrics']['rmse']:.4f}",
            f"- Run ID: `{best['run_id']}`",
        ]
    if ANALYSIS_PATH.exists():
        report += ["", ANALYSIS_PATH.read_text(encoding="utf-8").strip()]

    content = "\n".join(report) + "\n"
    Path(output_path).write_text(content, encoding="utf-8")
    return content


def main() -> List[Dict[str, Any]]:
    """Run all experiments and generate report."""
    parser = argparse.ArgumentParser(description="Run the hyperparameter experiments")
    parser.add_argument(
        "--register", action="store_true", help="Register the best run afterwards"
    )
    args = parser.parse_args()

    setup_mlflow(experiment_name=TUNING_EXPERIMENT_NAME)
    results = run_all_experiments()
    ranked = rank_results(results)
    if not ranked:
        raise SystemExit("All experiments failed, see the errors above")

    seeded = [r["config"] for r in ranked if r["config"]["model_type"] != "knn"][:2]
    logger.info("Measuring the effect of the random seed...")
    stability = measure_seed_stability(seeded)

    create_charts(ranked)
    generate_experiment_report(results, stability=stability)

    logger.info("Top 5 runs in MLflow:")
    top_runs = compare_runs(TUNING_EXPERIMENT_NAME, metric=SELECTION_METRIC, top_n=5)
    for i, run in enumerate(top_runs, 1):
        logger.info(f"  {i}. {run['metrics'][SELECTION_METRIC]:.4f} - {run['params']}")

    if args.register:
        registered = register_best_model(TUNING_EXPERIMENT_NAME, metric=SELECTION_METRIC)
        logger.info(
            f"Registered v{registered['version']} in {registered['stage']}: "
            f"{registered['reason']}"
        )

    logger.info(f"Report saved to: {REPORT_PATH}")
    logger.info(f"View experiments in MLflow UI: {MLFLOW_TRACKING_URI}")
    return results


if __name__ == "__main__":
    main()
