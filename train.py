"""Compare models on the same three folds, then refit the winner."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

from prepare import ROOT, PRICE
from features import BASIC, features, reference_tables

SEED = 42


def forest(leaf):
    return RandomForestRegressor(n_estimators=25, min_samples_leaf=leaf,
                                 max_samples=0.5, max_features=1.0,
                                 n_jobs=5, random_state=SEED)


def validate(x, y):
    # A mutation can contain several dispositions. Split the unique IDs first.
    ids = x.index.get_level_values("id_mutation")
    unique = ids.unique()
    folds = []
    for _, valid in KFold(3, shuffle=True, random_state=SEED).split(unique):
        folds.append(ids.isin(unique[valid]))
    candidates = [
        ("Linear", LinearRegression(), BASIC + ["post_mean"]),
        ("Tree", DecisionTreeRegressor(min_samples_leaf=25, random_state=SEED), list(x)),
        ("Forest without prior prices", forest(5), BASIC),
        ("Forest with postcode mean", forest(5), BASIC + ["post_mean"]),
        ("Full forest, leaf 5", forest(5), list(x)),
        ("Full forest, leaf 2", forest(2), list(x)),
        ("Full forest, leaf 10", forest(10), list(x)),
    ]
    scores = []
    for name, model, columns in candidates:
        inputs = x[columns]
        for fold, valid in enumerate(folds, start=1):
            model.fit(inputs.loc[~valid], y.loc[~valid])
            actual = y.loc[valid]
            if isinstance(model, LinearRegression):
                # Write out the linear prediction as in Lecture 3.
                predicted = (inputs.loc[valid] * model.coef_).sum(axis=1) + model.intercept_
            else:
                predicted = model.predict(inputs.loc[valid])
            assert np.isfinite(predicted).all()
            error = predicted - actual
            scores.append(dict(model=name, fold=fold, n=len(actual),
                               rmse=np.sqrt((error**2).mean()), mre=(error.abs()/actual).mean()))
            print(scores[-1], flush=True)
        pd.DataFrame(scores).to_csv(ROOT / "validation.csv", index=False)
    means = pd.DataFrame(scores).groupby("model")[["rmse", "mre"]].mean()
    print(means.sort_values("rmse"), flush=True)
    best = means.rmse.idxmin()
    return next(candidate for candidate in candidates if candidate[0] == best)


def train():
    data = pd.read_pickle(ROOT / "development.pkl")
    early = data.date < "2025-07-01"
    tables = reference_tables(data[early])
    fit = data[~early]
    x = features(fit, tables)
    y = fit[PRICE]
    print("Reference, fitting:", early.sum(), len(y), flush=True)
    name, model, columns = validate(x, y)
    model.fit(x[columns], y)
    print("Selected:", name, flush=True)
    joblib.dump((model, columns, tables), ROOT / "model.joblib", compress=3)


if __name__ == "__main__":
    train()
