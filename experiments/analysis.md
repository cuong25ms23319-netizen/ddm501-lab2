## Analysis

**SVD is the only family that beats the baseline.** The two SVD models with 20 epochs
have a test RMSE of about 0.935, against 0.944 for user and movie averages. All KNN and
NMF models are above 1.0, worse than the averages. A likely reason is that SVD, as
configured here, includes user and movie biases ("this user rates high", "this movie is
liked"), while `KNNBasic` and the default NMF do not. In MovieLens these biases explain
most of what can be predicted, which is also why the gain over the baseline is small.

**More training made SVD worse.** With 100 factors, going from 20 to 50 epochs lowers the
RMSE on seen ratings from about 0.70 to 0.34, but raises it on unseen ratings from 0.948
to 0.974. The model with 150 factors and a higher learning rate shows the same pattern.
This is overfitting: the extra capacity memorizes ratings. Stronger regularization was not
tested and is the first thing to try with larger models.

**For KNN, the number of neighbours matters more than the similarity.** Going from 20 to 40
neighbours improves RMSE by 0.008. Changing cosine to pearson improves it by 0.0005, which
is less than the variation between folds.

**50 and 100 factors are practically equal.** The difference is about 0.001, while changing
only the random seed moves each model by 0.002 to 0.003, and their ranges overlap. These
experiments do not show that one of them is more accurate.

## Recommendation

Use **SVD with 20 epochs**. The pipeline default (100 factors) stays in Production: the
50-factor model is registered in Staging, because its advantage is below the promotion
threshold of 0.001. If model size or training time becomes important, 50 factors is the
better choice, with half the parameters and no measurable loss of quality.

## Limitations

- MovieLens 100K is a fixed dataset from 1997-1998. The weekly retraining therefore uses
  the same data each time. The data version is logged, so a real update would be visible.
- The split is random, not by date, so the results do not show how well the model predicts
  future ratings.
- Only nine configurations were tested. Regularization, `SVDpp` and `KNNBaseline` were not.
- CV RMSE is higher than test RMSE because each fold trains on 64% of the data, and the
  final model on 80%. Compare models within a column, not across columns.
