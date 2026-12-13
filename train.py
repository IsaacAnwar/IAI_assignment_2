import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from prepare import ROOT, PRICE
from features import AREA, BASIC, NEARBY, features, reference_tables

SEED = 42
FIRST = 4
VALIDATION = [9, 10, 11]
ALL = BASIC + AREA + NEARBY
PRICE_FOREST = "Forest, plus nearby sales"
LOG_FOREST = "Forest on log price"
AVERAGE = "Average of both forests"


def forest(leaf=10, trees=40):
    return RandomForestRegressor(n_estimators=trees, min_samples_leaf=leaf, max_samples=0.5,
                                 max_features=0.4, n_jobs=-1, random_state=SEED)


def monthly_features(data):
    month = data.date.str[5:7].astype(int)
    parts = []
    for m in range(FIRST, 12):
        x = features(data[month == m], reference_tables(data[month < m]))
        parts.append(x.assign(month=m))
        print("Features for month", m, len(x), flush=True)
    return pd.concat(parts)


def neighbour_inputs(x):
    return pd.DataFrame({"north": x.latitude, "east": x.longitude,
                         "built": np.log1p(x.built), "land": np.log1p(x.surface_terrain),
                         "rooms": np.log1p(x.rooms), "house": x.house.clip(upper=1),
                         "flat": x.flat.clip(upper=1), "business": x.business.clip(upper=1)})


def neighbour_predictions(x, y, fit, valid, sizes=(5, 10, 20, 40), weight=30):
    scaler = StandardScaler()
    inputs = neighbour_inputs(x)
    train, test = scaler.fit_transform(inputs[fit]), scaler.transform(inputs[valid])
    train[:, :2] *= weight
    test[:, :2] *= weight
    for k in sizes:
        model = KNeighborsRegressor(n_neighbors=k, n_jobs=-1).fit(train, y[fit])
        yield f"Nearest neighbours, k={k}", model.predict(test)


def candidates():
    return [
        ("Linear regression", make_pipeline(StandardScaler(), LinearRegression()),
         BASIC + ["post_mean"], False),
        ("Single decision tree", DecisionTreeRegressor(min_samples_leaf=25, random_state=SEED),
         ALL, False),
        ("Forest, property details only", forest(), BASIC, False),
        ("Forest, plus area prices", forest(), BASIC + AREA, False),
        (PRICE_FOREST, forest(), ALL, False),
        (LOG_FOREST, forest(), ALL, True),
    ]


def metrics(name, month, actual, predicted):
    error = predicted - actual
    return dict(model=name, month=month, n=len(actual), rmse=np.sqrt((error**2).mean()),
                mre=(error.abs() / actual).mean(), mean_error=error.mean())


def mean_error(model, inputs, actual):
    return (model.predict(inputs) - actual).mean()


def leaf_search(x, y):
    folds = []
    for m in VALIDATION:
        fit = (x.month < m).to_numpy()
        valid = (x.month == m).to_numpy()
        folds.append((fit, valid))
    scoring = {"rmse": "neg_root_mean_squared_error",
               "mre": "neg_mean_absolute_percentage_error",
               "bias": mean_error}
    grid = GridSearchCV(forest(), {"min_samples_leaf": [5, 10, 20]}, cv=folds,
                        scoring=scoring, refit=False, verbose=2)
    grid.fit(x[ALL], y)
    results = pd.DataFrame(grid.cv_results_)
    scores = []
    for _, row in results.iterrows():
        leaf = row.param_min_samples_leaf
        name = PRICE_FOREST if leaf == 10 else f"Forest, {leaf} sales per leaf"
        for fold, m in enumerate(VALIDATION):
            prefix = f"split{fold}_test_"
            scores.append(dict(model=name, month=m, n=(x.month == m).sum(),
                               rmse=-row[prefix + "rmse"], mre=-row[prefix + "mre"],
                               mean_error=row[prefix + "bias"]))
    return scores


def validate(x, y):
    scores = leaf_search(x, y)
    for m in VALIDATION:
        fit, valid = x.month < m, x.month == m
        actual = y[valid]
        saved = {}
        for name, model, columns, log in candidates():
            target = np.log(y[fit]) if log else y[fit]
            predicted = model.fit(x.loc[fit, columns], target).predict(x.loc[valid, columns])
            saved[name] = np.exp(predicted) if log else predicted
        for name, predicted in neighbour_predictions(x, y, fit, valid):
            saved[name] = predicted
        saved[AVERAGE] = (saved[PRICE_FOREST] + saved[LOG_FOREST]) / 2
        for name, predicted in saved.items():
            if name != PRICE_FOREST:
                scores.append(metrics(name, m, actual, predicted))
        print("Validated month", m, flush=True)
    scores = pd.DataFrame(scores)
    scores.to_csv(ROOT / "validation.csv", index=False)
    means = scores.groupby("model")[["rmse", "mre", "mean_error"]].mean()
    print(means.sort_values("rmse").round(4).to_string(), flush=True)
    close = means[means.rmse <= 1.01 * means.rmse.min()]
    means.loc[["Forest, property details only", "Forest, plus area prices",
               PRICE_FOREST]].to_csv(ROOT / "feature_sets.csv")
    return close.mre.idxmin()


def save_importances(models):
    weights = {}
    for model, columns, log in models:
        label = "log_price" if log else "price"
        weights[label] = pd.Series(model.feature_importances_, index=columns)
    table = pd.DataFrame(weights)
    table.sort_values("price", ascending=False).to_csv(ROOT / "feature_importances.csv",
                                                       index_label="feature")


def train():
    data = pd.read_pickle(ROOT / "development.pkl")
    x = monthly_features(data)
    y = data[PRICE].reindex(x.index)
    name = validate(x, y)
    print("Selected:", name, flush=True)
    if name != AVERAGE:
        raise ValueError("This data no longer selects the submitted pair of forests.")
    options = {option[0]: option[1:] for option in candidates()}
    chosen = [PRICE_FOREST, LOG_FOREST]
    models = []
    for part in chosen:
        model, columns, log = options[part]
        model.fit(x[columns], np.log(y) if log else y)
        models.append((model, columns, log))
    save_importances(models)
    joblib.dump((models, reference_tables(data)), ROOT / "model.joblib", compress=("xz", 3))
    print("Saved model.joblib", round((ROOT / "model.joblib").stat().st_size / 1e6), "MB")


if __name__ == "__main__":
    train()
