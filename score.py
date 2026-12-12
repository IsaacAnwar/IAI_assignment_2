"""Score the supplied December holdout only. Run after evaluate.py."""
import joblib
import numpy as np
import pandas as pd

from prepare import ROOT, KEY, PRICE, read_sales, bundle_rows
from features import features

CITIES = {"31555": "Toulouse", "06088": "Nice", "44109": "Nantes", "34172": "Montpellier",
          "67482": "Strasbourg", "33063": "Bordeaux", "59350": "Lille", "35238": "Rennes"}


def city(code):
    # Paris, Lyon and Marseille have one municipality code per district.
    for start, name in [("751", "Paris"), ("6938", "Lyon"), ("132", "Marseille")]:
        if code.startswith(start):
            return name
    return CITIES.get(code, "Elsewhere")


def summarize(frame, group):
    return frame.groupby(group, observed=True).agg(
        n=("actual", "size"), mean_sale=("actual", "mean"),
        rmse=("squared", lambda s: np.sqrt(s.mean())), mre=("relative", "mean"),
        mae=("absolute", "mean"), mean_error=("error", "mean"),
        within_20pct=("relative", lambda s: (s <= 0.20).mean())
    ).rename_axis("segment").reset_index()


def december():
    """Return one row per December sale with its inputs, prediction and errors."""
    raw = read_sales(ROOT / "test.csv", training=True)
    truth = raw.groupby(KEY)[PRICE].first()
    pred = pd.read_csv(ROOT / "predictions.csv", dtype={c: str for c in KEY}).set_index(KEY)
    assert pred.index.is_unique and pred.index.sort_values().equals(truth.index)
    assert np.isfinite(pred.prediction).all() and truth.between(30000, 1000000).all()
    data = bundle_rows(raw)
    _, tables = joblib.load(ROOT / "model.joblib")
    x = features(data, tables)
    data["predicted"] = pred.prediction
    data["actual"] = truth
    data["error"] = data.predicted - truth
    data["squared"] = data.error**2
    data["absolute"] = data.error.abs()
    data["relative"] = data.absolute / data.actual
    # Reference counts are sales per month over eleven months.
    data["earlier_sales"] = (x.town_sales * 11).round()
    data["volume"] = pd.cut(data.earlier_sales, [-1, 0, 19, 199, np.inf],
                            labels=["0 sales", "1-19", "20-199", "200+"])
    data["price_band"] = pd.cut(truth, [0, 100000, 300000, 600000, 1000000],
                                labels=["Up to 100k", "100k to 300k", "300k to 600k", "Over 600k"])
    data["area_band"] = pd.cut(data.built, [0, 40, 80, 120, 160, np.inf],
                               labels=["Up to 40", "41 to 80", "81 to 120", "121 to 160", "Over 160"])
    data["complexity"] = np.where(data.parcels == 1, "One parcel", "Several parcels")
    codes = data.code_commune
    data["department"] = np.where(codes.str.startswith("97"), codes.str[:3], codes.str[:2])
    data["city"] = codes.map(city)
    data["all_sales"] = "December"
    # This rule can be applied before knowing the price.
    simple = ((data.kind == "Apartment") & (data.flat == 1) & (data.parcels == 1)
              & (data.earlier_sales >= 200) & (x.street_m2 > 0) & (data.built > 0))
    data["use"] = np.where(simple, "Review candidate", "Other sales")
    return data, x


def score():
    data, _ = december()
    reports = {col: summarize(data, col) for col in
               ["all_sales", "kind", "volume", "price_band", "complexity", "use", "department"]}
    for kind in ["House", "Apartment"]:
        subset = data[data.kind == kind]
        for col in ["volume", "complexity", "area_band", "price_band", "city"]:
            reports[kind + " by " + col] = summarize(subset, col)
    result = pd.concat(reports, names=["comparison"]).reset_index(level=0)
    # Contributions to the two error totals, always relative to all of December.
    result["sale_share"] = result.n / len(data)
    result["squared_error_share"] = result.n * result.rmse**2 / data.squared.sum()
    result["relative_error_share"] = result.n * result.mre / data.relative.sum()
    result.to_csv(ROOT / "test_results.csv", index=False)
    print(result[result.comparison != "department"].round(4).to_string(index=False))


if __name__ == "__main__":
    score()
