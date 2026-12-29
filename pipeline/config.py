"""
Configuration settings for ML Pipeline.
"""

import os
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Surprise downloads datasets here. In Docker this folder is a volume.
os.environ.setdefault("SURPRISE_DATA_FOLDER", str(DATA_DIR))

# =============================================================================
# MLflow Configuration
# =============================================================================
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5050")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "movie-rating-prediction")
TUNING_EXPERIMENT_NAME = "hyperparameter-tuning"
REGISTERED_MODEL_NAME = "movie-rating-model"

# =============================================================================
# Data Configuration
# =============================================================================
DATASET_NAME = "ml-100k"  # MovieLens 100K
TEST_SIZE = 0.2
RANDOM_STATE = 42  # Used for the split, cross-validation folds and model init
CV_FOLDS = 5

# =============================================================================
# Model Promotion
# =============================================================================
MAX_RMSE = 1.0  # Upper limit for registering a model
# A new model replaces Production only if its cross-validated RMSE is lower by at
# least this much. It avoids replacing models over noise.
MIN_IMPROVEMENT = 0.001

# =============================================================================
# Model Configuration
# =============================================================================
# Available model types: 'svd', 'nmf', 'knn'
DEFAULT_MODEL_TYPE = "svd"

# Default hyperparameters for each model type
MODEL_CONFIGS = {
    "svd": {
        "n_factors": 100,
        "n_epochs": 20,
        "lr_all": 0.005,
        "reg_all": 0.02,
    },
    "nmf": {
        "n_factors": 50,
        "n_epochs": 50,
    },
    "knn": {
        "k": 40,
        "sim_options": {
            "name": "cosine",
            "user_based": True,
        },
    },
}

# =============================================================================
# Experiment Configurations for Hyperparameter Tuning
# =============================================================================
EXPERIMENT_CONFIGS = [
    # SVD experiments
    {"model_type": "svd", "n_factors": 50, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 100, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 100, "n_epochs": 50, "lr_all": 0.005, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 150, "n_epochs": 30, "lr_all": 0.01, "reg_all": 0.02},
    
    # NMF experiments
    {"model_type": "nmf", "n_factors": 50, "n_epochs": 50},
    {"model_type": "nmf", "n_factors": 100, "n_epochs": 50},
    
    # KNN experiments
    {"model_type": "knn", "k": 20, "sim_options": {"name": "cosine", "user_based": True}},
    {"model_type": "knn", "k": 40, "sim_options": {"name": "cosine", "user_based": True}},
    {"model_type": "knn", "k": 40, "sim_options": {"name": "pearson", "user_based": True}},
]

# =============================================================================
# Airflow Configuration
# =============================================================================
AIRFLOW_DAG_ID = "movie_rating_training"
AIRFLOW_SCHEDULE = "@weekly"  # Run weekly
