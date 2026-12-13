"""Choose the model with GridSearchCV (Lecture 15), then save the refitted winner."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from prepare import ROOT, PRICE
from features import BASIC, features, reference_tables

SEED = 42

# One entry per model, as in Lecture 15 slide 29. Forest values come from the
# Lecture 19 practice (min_samples_leaf, max_samples) and from the earlier code.
FOREST = RandomForestRegressor(n_estimators=25, random_state=SEED, n_jobs=4)
PARAM_GRID = [
    {"model": [LinearRegression()]},
    {"model": [DecisionTreeRegressor(random_state=SEED)],
     "model__min_samples_leaf": [5, 25, 100]},
    {"model": [FOREST],
     "model__min_samples_leaf": [2, 5, 10],
     "model__max_samples": [0.1, 0.25, 0.5],
     "model__max_features": [0.5, 1.0]},
]
SCORING = {"rmse": "neg_root_mean_squared_error",
           "mre": "neg_mean_absolute_percentage_error"}


def train():
    data = pd.read_pickle(ROOT / "development.pkl")
    early = data.date < "2025-07-01"
    tables = reference_tables(data[early])
    # Shuffle the fitting rows, because cv=3 without shuffling takes consecutive blocks.
    fit = data[~early].sample(frac=1, random_state=SEED)
    x = features(fit, tables)
    y = fit[PRICE]
    print("Reference, fitting:", early.sum(), len(y), flush=True)

    # A mutation with several dispositions can land in different folds.
    per_mutation = x.groupby(level="id_mutation").size()
    print(f"Mutations with more than one disposition: {(per_mutation > 1).sum():,} "
          f"of {len(per_mutation):,} ({(per_mutation > 1).mean():.1%})", flush=True)

    pipe = Pipeline([("model", LinearRegression())])
    grid = GridSearchCV(pipe, PARAM_GRID, cv=3, scoring=SCORING, refit="rmse",
                        n_jobs=1, verbose=2)
    grid.fit(x, y)

    # Save the useful cv_results_ columns. Scores are positive errors.
    results = pd.DataFrame(grid.cv_results_)
    table = pd.DataFrame({"model": results.param_model.map(lambda m: type(m).__name__),
                          "params": results.params.map(
                              lambda p: {k.replace("model__", ""): v for k, v in p.items() if k != "model"})})
    for metric in ["rmse", "mre"]:
        table["mean_" + metric] = -results["mean_test_" + metric]
        for fold in range(3):
            table[f"fold{fold + 1}_{metric}"] = -results[f"split{fold}_test_{metric}"]
    table = table.sort_values("mean_rmse")
    table.to_csv(ROOT / "validation.csv", index=False)
    print(table.to_string(index=False), flush=True)

    best = grid.best_estimator_.named_steps["model"]
    print("Selected:", grid.best_params_, flush=True)

    # Feature sets, compared with cross_val_score (Lecture 15 slide 24).
    best_forest = table[table.model == "RandomForestRegressor"].iloc[0].params
    feature_sets = {"basic": BASIC,
                    "basic + post_mean": BASIC + ["post_mean"],
                    "all": list(x)}
    rows = []
    for name, columns in feature_sets.items():
        forest = RandomForestRegressor(n_estimators=25, random_state=SEED, n_jobs=4, **best_forest)
        rmse = -cross_val_score(forest, x[columns], y, cv=3, scoring=SCORING["rmse"])
        mre = -cross_val_score(forest, x[columns], y, cv=3, scoring=SCORING["mre"])
        rows.append(dict(features=name, n_features=len(columns),
                         mean_rmse=rmse.mean(), mean_mre=mre.mean()))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "feature_sets.csv", index=False)

    # Feature importances of the refitted model (Lecture 19 practice).
    if hasattr(best, "feature_importances_"):
        importances = pd.Series(best.feature_importances_, index=x.columns)
        importances = importances.sort_values(ascending=False)
        importances.rename("importance").to_csv(ROOT / "feature_importances.csv", index_label="feature")
        print(importances.head(10), flush=True)
        importances.plot(kind="bar", figsize=(9, 5))
        plt.title("Feature importances of the selected model")
        plt.ylabel("Importance")
        plt.tight_layout()
        plt.savefig(ROOT / "feature_importances.png", dpi=150)

    columns = list(x)
    joblib.dump((best, columns, tables), ROOT / "model.joblib", compress=3)


if __name__ == "__main__":
    train()
