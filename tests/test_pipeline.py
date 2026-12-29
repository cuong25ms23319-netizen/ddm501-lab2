"""
Unit tests for ML Pipeline.

Run tests with:
    pytest tests/ -v
    pytest tests/ -v -m "not slow"
    pytest tests/ -v --cov=pipeline
"""

import os
import subprocess
import sys

import mlflow
import pytest


class TestDataIngestion:
    """Tests for data ingestion module."""
    
    def test_load_data_returns_dataset(self):
        """Test that load_data returns a dataset object."""
        from pipeline.data_ingestion import load_data
        
        data = load_data('ml-100k')
        assert data is not None
    
    def test_split_data_returns_train_test(self):
        """Test that split_data returns trainset and testset."""
        from pipeline.data_ingestion import load_data, split_data
        
        data = load_data('ml-100k')
        trainset, testset = split_data(data, test_size=0.2)
        
        assert trainset is not None
        assert testset is not None
        assert len(testset) > 0
    
    def test_get_data_stats(self):
        """Test that get_data_stats returns correct statistics."""
        from pipeline.data_ingestion import get_data_stats, load_data
        
        data = load_data('ml-100k')
        stats = get_data_stats(data)
        
        assert 'n_users' in stats
        assert 'n_items' in stats
        assert 'n_ratings' in stats
        assert stats['n_users'] > 0
        assert stats['n_items'] > 0

    def test_split_is_reproducible(self):
        """Test that two splits put the same ratings in the test set."""
        from pipeline.data_ingestion import load_and_split

        assert load_and_split()[1] == load_and_split()[1]

    def test_data_version_is_a_hash(self):
        """Test that the data version identifies the file."""
        from pipeline.data_ingestion import load_and_split

        assert len(load_and_split()[2]["data_version"]) == 64

    def test_unknown_dataset_raises(self):
        """Test that a wrong dataset name is an error."""
        from pipeline.data_ingestion import load_data

        with pytest.raises(ValueError):
            load_data("no-such-dataset")


class TestPreprocessing:
    """Tests for preprocessing module."""
    
    def test_validate_trainset(self):
        """Test trainset validation."""
        from pipeline.data_ingestion import load_and_split
        from pipeline.preprocessing import validate_trainset
        
        trainset, _, _ = load_and_split()
        report = validate_trainset(trainset)
        
        assert 'is_valid' in report
        assert report['is_valid'] == True
    
    def test_get_rating_distribution(self):
        """Test rating distribution calculation."""
        from pipeline.data_ingestion import load_and_split
        from pipeline.preprocessing import get_rating_distribution
        
        trainset, _, _ = load_and_split()
        dist = get_rating_distribution(trainset)
        
        assert 'mean' in dist
        assert 'std' in dist
        assert 1.0 <= dist['mean'] <= 5.0

    def test_valid_data_is_accepted(self, small_data):
        """Test that valid data does not stop the pipeline."""
        from pipeline.preprocessing import preprocess_data, require_valid_data

        require_valid_data(preprocess_data(*small_data))

    def test_invalid_data_stops_the_pipeline(self, small_data):
        """Test that a test set that is too small raises an error."""
        from pipeline.preprocessing import preprocess_data, require_valid_data

        trainset, testset = small_data
        with pytest.raises(ValueError, match="Too few test ratings"):
            require_valid_data(preprocess_data(trainset, testset[:3]))


class TestTraining:
    """Tests for training module."""
    
    def test_list_available_models(self):
        """Test that available models are listed."""
        from pipeline.training import list_available_models
        
        models = list_available_models()
        assert 'svd' in models
        assert 'nmf' in models
        assert 'knn' in models
    
    def test_get_default_params(self):
        """Test getting default parameters."""
        from pipeline.training import get_default_params
        
        params = get_default_params('svd')
        assert 'n_factors' in params
        assert 'n_epochs' in params
    
    @pytest.mark.parametrize("model_type", ["svd", "nmf", "knn"])
    def test_train_model(self, small_data, experiment, model_type):
        """Test training, and that everything is logged to MLflow."""
        from pipeline.training import get_default_params, train_model

        params = get_default_params(model_type)
        model, run_id = train_model(
            small_data[0], model_type=model_type, tags={"data_version": "abc"}, **params
        )

        run = mlflow.get_run(run_id)
        assert 1 <= model.predict("u1", "i1").est <= 5
        assert run.info.status == "FINISHED"
        assert run.data.params["model_type"] == model_type
        assert run.data.tags["data_version"] == "abc"
        logged = {f.path for f in mlflow.MlflowClient().list_artifacts(run_id)}
        assert {f"model_{model_type}.pkl", "model"} <= logged

    def test_nested_params_are_logged(self, small_data, experiment):
        """Test that KNN runs can be compared by similarity in the UI."""
        from pipeline.training import train_model

        _, run_id = train_model(
            small_data[0], "knn", k=5, sim_options={"name": "pearson", "user_based": True}
        )
        assert mlflow.get_run(run_id).data.params["sim_options.name"] == "pearson"

    def test_training_is_reproducible(self, small_data, experiment):
        """Test that the same configuration gives the same predictions."""
        from pipeline.training import train_model

        first, _ = train_model(small_data[0], "svd", n_factors=5)
        second, _ = train_model(small_data[0], "svd", n_factors=5)
        assert first.predict("u1", "i1").est == second.predict("u1", "i1").est

    def test_cross_validation_metrics(self, small_data, experiment):
        """Test that cross-validation is logged when requested."""
        from pipeline.training import train_model

        _, run_id = train_model(small_data[0], "svd", cv_folds=3, n_factors=5)
        metrics = mlflow.get_run(run_id).data.metrics
        assert 0 < metrics["cv_train_rmse_mean"] < metrics["cv_rmse_mean"] < 2

    @pytest.mark.parametrize(
        "model_type, params",
        [("xgboost", {}), ("knn", {"n_factors": 7}), ("svd", {"n_factor": 7})],
    )
    def test_invalid_config_raises_without_a_run(
        self, small_data, experiment, model_type, params
    ):
        """Test that typos are errors and leave no run behind."""
        from pipeline.training import train_model

        with pytest.raises(ValueError):
            train_model(small_data[0], model_type, **params)
        assert mlflow.search_runs(experiment_names=[experiment]).empty

    def test_train_with_config_keeps_config(self, small_data, experiment):
        """Test that the configuration dictionary is not modified."""
        from pipeline.training import train_with_config

        config = {"model_type": "svd", "n_factors": 5}
        train_with_config(small_data[0], config)
        assert config == {"model_type": "svd", "n_factors": 5}


class TestEvaluation:
    """Tests for evaluation module."""
    
    def test_create_prediction_distribution_plot(self):
        """Test plot creation."""
        from surprise import SVD, Dataset
        from surprise.model_selection import train_test_split

        from pipeline.evaluation import create_prediction_distribution_plot
        
        # Quick training for test
        data = Dataset.load_builtin('ml-100k')
        trainset, testset = train_test_split(data, test_size=0.1)
        model = SVD(n_factors=10, n_epochs=5)
        model.fit(trainset)
        predictions = model.test(testset[:100])
        
        fig = create_prediction_distribution_plot(predictions)
        assert fig is not None

    def test_evaluate_model_logs_metrics_and_plots(self, small_data, experiment):
        """Test that evaluation results are added to the training run."""
        from pipeline.evaluation import evaluate_model
        from pipeline.training import train_model

        model, run_id = train_model(small_data[0], "svd", n_factors=5)
        metrics = evaluate_model(model, small_data[1], run_id)

        assert metrics["mse"] == pytest.approx(metrics["rmse"] ** 2)
        assert metrics["coverage"] == 100
        assert mlflow.get_run(run_id).data.metrics["rmse"] == metrics["rmse"]
        logged = {f.path for f in mlflow.MlflowClient().list_artifacts(run_id)}
        assert {"prediction_distribution.png", "error_by_rating.png"} <= logged

    def test_additional_metrics_values(self):
        """Test the formulas on two known predictions."""
        from surprise import Prediction

        from pipeline.evaluation import calculate_additional_metrics

        metrics = calculate_additional_metrics([
            Prediction("u", "i", 4.0, 3.0, {"was_impossible": False}),
            Prediction("u", "j", 2.0, 3.0, {"was_impossible": True}),
        ])
        assert metrics == {"mse": 1.0, "mape": 37.5, "coverage": 50.0, "n_predictions": 2}

    def test_empty_testset_raises(self, small_data):
        """Test that evaluating on nothing is an error."""
        from surprise import SVD

        from pipeline.evaluation import evaluate_model

        with pytest.raises(ValueError):
            evaluate_model(SVD().fit(small_data[0]), [], "unused")


class TestRegistry:
    """Tests for registry module."""
    
    def test_list_registered_models(self):
        """Test listing registered models."""
        from pipeline.registry import list_registered_models
        
        # This should not raise an error
        models = list_registered_models()
        assert isinstance(models, list)


    @pytest.fixture
    def trained_run(self, small_data, experiment):
        """A trained and evaluated run."""
        from pipeline.evaluation import evaluate_model
        from pipeline.training import train_model

        model, run_id = train_model(small_data[0], "svd", cv_folds=3, n_factors=5)
        evaluate_model(model, small_data[1], run_id)
        # The synthetic data has no taste to learn, so set a baseline to beat
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metric("baseline_rmse", 1.0)
        return run_id, model

    def test_find_best_run(self, experiment):
        """Test that the lowest RMSE wins and runs without RMSE are ignored."""
        from pipeline.registry import compare_runs, find_best_run

        for name, rmse in (("a", 0.95), ("b", 0.91), ("c", None)):
            with mlflow.start_run(run_name=name):
                if rmse:
                    mlflow.log_metric("rmse", rmse)
        assert find_best_run(experiment)["metrics"]["rmse"] == 0.91
        assert [r["metrics"]["rmse"] for r in compare_runs(experiment)] == [0.91, 0.95]

    def test_find_best_run_errors(self, experiment):
        """Test the errors for a missing experiment and an empty one."""
        from pipeline.registry import find_best_run

        with pytest.raises(ValueError, match="not found"):
            find_best_run("no-such-experiment")
        with pytest.raises(ValueError, match="No finished run"):
            find_best_run(experiment)

    @pytest.mark.parametrize(
        "metrics, expected",
        [
            ({"rmse": 0.93, "baseline_rmse": 0.94}, True),
            ({"rmse": 0.95, "baseline_rmse": 0.94}, False),
            ({"rmse": 1.10, "baseline_rmse": 1.20}, False),
            ({}, False),
            (None, False),
        ],
    )
    def test_quality_gate(self, metrics, expected):
        """Test that a model must beat both limits."""
        from pipeline.registry import passes_quality_gate

        assert passes_quality_gate(metrics) is expected

    @pytest.mark.parametrize(
        "cv_rmse, data_version, expected",
        [(0.930, "v1", True), (0.9395, "v1", False), (0.950, "v1", False), (0.950, "v2", True)],
    )
    def test_should_promote(self, cv_rmse, data_version, expected):
        """Test that Production is replaced only for a clear improvement."""
        from pipeline.registry import should_promote

        def run(run_id, value, version):
            return {
                "run_id": run_id,
                "metrics": {"cv_rmse_mean": value},
                "tags": {"data_version": version},
            }

        production = run("old", 0.940, "v1")
        assert should_promote(run("new", cv_rmse, data_version), production)[0] is expected
        assert should_promote(run("new", cv_rmse, data_version), None)[0] is True

    def test_register_and_replace(self, trained_run, experiment):
        """Test versions and stages when a run is registered, repeated and replaced."""
        from pipeline.registry import get_production_model, register_best_model

        run_id, _ = trained_run
        name = f"model-{experiment}"
        assert get_production_model(name) is None

        first = register_best_model(experiment, name)
        again = register_best_model(experiment, name)
        assert (first["version"], first["stage"]) == ("1", "Production")
        assert (again["version"], again["stage"]) == ("1", "Production")

        # A copy of the run with a better score
        source = mlflow.get_run(run_id)
        with mlflow.start_run() as better:
            mlflow.log_metrics({
                **source.data.metrics,
                "cv_rmse_mean": source.data.metrics["cv_rmse_mean"] - 0.1,
            })
        second = register_best_model(experiment, name, run_id=better.info.run_id)
        assert (second["version"], second["stage"]) == ("2", "Production")
        stages = {
            v.version: v.current_stage
            for v in mlflow.MlflowClient().search_model_versions(f"name = '{name}'")
        }
        assert {str(k): v for k, v in stages.items()} == {"1": "Archived", "2": "Production"}

    def test_bad_model_is_not_registered(self, experiment):
        """Test that the quality gate cannot be bypassed."""
        from pipeline.registry import list_registered_models, register_best_model

        with mlflow.start_run():
            mlflow.log_metric("rmse", 1.5)
        with pytest.raises(ValueError, match="quality gate"):
            register_best_model(experiment, "bad-model")
        assert "bad-model" not in [m["name"] for m in list_registered_models()]

    def test_registered_model_loads_in_a_new_process(self, trained_run, experiment, tmp_path):
        """Test what a consumer does: load from the registry without our code."""
        from pipeline.registry import register_best_model

        _, model = trained_run
        name = f"model-{experiment}"
        register_best_model(experiment, name)
        code = (
            "import mlflow, pandas as pd;"
            f"m = mlflow.pyfunc.load_model('models:/{name}/Production');"
            "print(m.predict(pd.DataFrame({'user_id': ['u1'], 'movie_id': ['i1']}))[0])"
        )
        output = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code],
            cwd=tmp_path, capture_output=True, text=True, check=True,
            # Keep pytest-cov from measuring the new process too
            env={k: v for k, v in os.environ.items() if not k.startswith("COV_")},
        ).stdout
        assert float(output.split()[-1]) == pytest.approx(model.predict("u1", "i1").est)


class TestExperiments:
    """Tests for the experiment runner."""

    def test_run_names_are_unique(self):
        """Test that every configuration can be recognized in the MLflow UI."""
        from experiments.run_experiments import describe_config
        from pipeline.config import EXPERIMENT_CONFIGS

        assert len({describe_config(c) for c in EXPERIMENT_CONFIGS}) == len(EXPERIMENT_CONFIGS)

    def test_failure_does_not_stop_the_others(self, small_data, experiment, monkeypatch, tmp_path):
        """Test the runner, the charts and the report with one bad configuration."""
        import experiments.run_experiments as runner

        monkeypatch.setattr(runner, "load_and_split", lambda: (*small_data, {}))
        results = runner.run_all_experiments(
            [
                {"model_type": "svd", "n_factors": 5},
                {"model_type": "svd", "typo": 1},
                {"model_type": "knn", "k": 5},
            ],
            experiment,
        )
        assert ["metrics" in r for r in results] == [True, False, True]

        runner.create_charts(runner.rank_results(results), tmp_path)
        report = runner.generate_experiment_report(results, str(tmp_path / "report.md"))
        assert "3 run, 2 successful, 1 failed" in report
        assert "svd n_factors=5" in report
        assert len(list(tmp_path.glob("*.png"))) == 2


class TestConfig:
    """Tests for configuration."""
    
    def test_config_values(self):
        """Test that config has required values."""
        from pipeline.config import (
            DATASET_NAME,
            DEFAULT_MODEL_TYPE,
            MODEL_CONFIGS,
            TEST_SIZE,
        )
        
        assert DATASET_NAME == 'ml-100k'
        assert 0 < TEST_SIZE < 1
        assert DEFAULT_MODEL_TYPE in ['svd', 'nmf', 'knn']
        assert 'svd' in MODEL_CONFIGS


# =============================================================================
# Integration Tests
# =============================================================================
class TestPipelineIntegration:
    """Integration tests for the complete pipeline."""
    
    @pytest.mark.slow
    def test_full_pipeline(self):
        """Test running the complete pipeline on MovieLens, with registration."""
        from pipeline.registry import get_production_model
        from pipeline.run_pipeline import run_pipeline

        results = run_pipeline(register=True, n_epochs=20)

        assert results["status"] == "completed"
        metrics = results["stages"]["evaluation"]["metrics"]
        assert metrics["rmse"] < metrics["baseline_rmse"]
        # A given parameter does not discard the other defaults
        assert results["stages"]["training"]["params"]["n_factors"] == 100
        production = get_production_model("movie-rating-model")
        assert production["run_id"] == results["stages"]["training"]["run_id"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
