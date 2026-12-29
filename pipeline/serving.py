"""
MLflow wrapper that makes a Surprise model loadable from the Model Registry.

MLflow has no built-in Surprise support. Logging the model through this class
gives it the standard interface:

    model = mlflow.pyfunc.load_model("models:/movie-rating-model/Production")
    model.predict(pandas.DataFrame({"user_id": ["196"], "movie_id": ["242"]}))
"""

import pickle

import mlflow.pyfunc


class RatingModel(mlflow.pyfunc.PythonModel):
    """Predicts ratings for a DataFrame with user_id and movie_id columns."""

    def load_context(self, context):
        """Load the pickled Surprise model stored with the MLflow model."""
        with open(context.artifacts["surprise_model"], "rb") as f:
            self.model = pickle.load(f)

    def predict(self, context, model_input, params=None):
        """Return one predicted rating per row."""
        return [
            float(self.model.predict(str(user_id), str(movie_id)).est)
            for user_id, movie_id in zip(model_input["user_id"], model_input["movie_id"])
        ]
