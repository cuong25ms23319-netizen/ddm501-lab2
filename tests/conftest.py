"""
Shared fixtures.

Tests never touch the real MLflow server: tracking goes to a temporary folder.
This is set before the pipeline is imported, because config.py reads it then.
"""

import os
import tempfile

os.environ["MLFLOW_TRACKING_URI"] = f"file:{tempfile.mkdtemp(prefix='mlflow_tests_')}"

import mlflow
import numpy as np
import pandas as pd
import pytest
from surprise import Dataset, Reader
from surprise.model_selection import train_test_split


@pytest.fixture(scope="session")
def small_data():
    """Small synthetic (trainset, testset) with user and item preferences."""
    rng = np.random.default_rng(0)
    users, items = rng.normal(0, 0.7, 40), rng.normal(0, 0.7, 30)
    rows = [
        (f"u{u}", f"i{i}", float(np.clip(round(3 + users[u] + items[i]), 1, 5)))
        for u in range(40)
        for i in range(30)
        if rng.random() < 0.6
    ]
    data = Dataset.load_from_df(
        pd.DataFrame(rows, columns=["user", "item", "rating"]), Reader(rating_scale=(1, 5))
    )
    return train_test_split(data, test_size=0.2, random_state=0)


@pytest.fixture
def experiment(request):
    """Use a separate MLflow experiment for each test."""
    name = request.node.name
    mlflow.set_experiment(name)
    return name
