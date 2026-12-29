"""
Tests for the Airflow DAG. They need Airflow, so they run in its container:

    docker compose exec airflow-scheduler python -m pytest -p no:cacheprovider tests/test_dag.py

They are skipped in the local environment.
"""

import pytest

pytest.importorskip("airflow")

from airflow.models import DagBag


@pytest.fixture(scope="module")
def dag():
    """The training DAG, loaded the way Airflow does it."""
    dag_bag = DagBag("/opt/airflow/dags", include_examples=False)
    assert dag_bag.import_errors == {}
    return dag_bag.dags["movie_rating_training"]


def test_schedule(dag):
    """Test that it runs weekly, one run at a time, without past runs."""
    assert dag.schedule_interval == "@weekly"
    assert dag.catchup is False
    assert dag.max_active_runs == 1


def test_dependencies(dag):
    """Test the complete task graph."""
    downstream = {t.task_id: t.downstream_task_ids for t in dag.tasks}
    assert downstream == {
        "load_data": {"preprocess_data", "cleanup"},
        "preprocess_data": {"train_model"},
        "train_model": {"evaluate_model"},
        "evaluate_model": {"decide_registration"},
        "decide_registration": {"register_model", "skip_registration"},
        "register_model": {"cleanup"},
        "skip_registration": {"cleanup"},
        "cleanup": set(),
    }


def test_cleanup_runs_after_failures(dag):
    """Test that cleanup is a teardown."""
    assert dag.get_task("cleanup").is_teardown


@pytest.mark.parametrize(
    "rmse, expected", [(0.93, "register_model"), (0.95, "skip_registration")]
)
def test_branch(dag, rmse, expected):
    """Test both decisions of the branch task."""

    class FakeTaskInstance:
        def xcom_pull(self, task_ids, key):
            return {"rmse": rmse, "baseline_rmse": 0.944}

    decide = dag.get_task("decide_registration").python_callable
    assert decide(ti=FakeTaskInstance()) == expected
