"""Score the supplied December holdout only. Run after evaluate.py."""
import joblib
import numpy as np
import pandas as pd

from prepare import ROOT, KEY, PRICE, read_sales, bundle_rows
from features import features


def summarize(frame, group):
    return frame.groupby(group, observed=True).agg(
        n=("actual", "size"), mean_sale=("actual", "mean"),
        rmse=("squared", lambda s: np.sqrt(s.mean())), mre=("relative", "mean"),
        mae=("absolute", "mean"), mean_error=("error", "mean"),
        within_20pct=("relative", lambda s: (s <= 0.20).mean())
    ).rename_axis("segment").reset_index()


def score():
    raw = read_sales(ROOT / "test.csv", training=True)
    truth = raw.groupby(KEY)[PRICE].first()
    pred = pd.read_csv(ROOT / "predictions.csv", dtype={c: str for c in KEY}).set_index(KEY)
    assert pred.index.is_unique and pred.index.sort_values().equals(truth.index)
    assert np.isfinite(pred.prediction).all() and truth.between(30000, 1000000).all()
    data = bundle_rows(raw)
    _, _, tables = joblib.load(ROOT / "model.joblib")
    x = features(data, tables)
    data["actual"] = truth
    data["error"] = pred.prediction - truth
    data["squared"] = data.error**2
    data["absolute"] = data.error.abs()
    data["relative"] = data.absolute / data.actual
    data["volume"] = pd.cut(x.town_sales, [-1, 0, 9, 99, np.inf],
                            labels=["0 sales", "1-9", "10-99", "100+"])
    data["price_band"] = pd.cut(truth, [0, 100000, 300000, 600000, 1000000],
                                labels=["Up to 100k", "100k to 300k", "300k to 600k", "Over 600k"])
    data["complexity"] = "Several parcels"
    data.loc[data.parcels == 1, "complexity"] = "One parcel"
    data["all_sales"] = "December"
    # This rule can be applied before knowing the price.
    simple = ((data.kind == "Apartment") & (data.flat == 1) & (data.parcels == 1)
              & (x.town_sales >= 100) & (x.street_m2 > 0) & (data.built > 0))
    data["use"] = "Other sales"
    data.loc[simple, "use"] = "Review candidate"
    reports = {col: summarize(data, col) for col in
               ["all_sales", "kind", "volume", "price_band", "complexity", "use"]}
    for kind in ["House", "Apartment"]:
        subset = data[data.kind == kind]
        for col in ["volume", "complexity"]:
            reports[kind + " by " + col] = summarize(subset, col)
    result = pd.concat(reports, names=["comparison"]).reset_index(level=0)
    # Contributions to the two error totals, always relative to all of December.
    result["sale_share"] = result.n / len(data)
    result["squared_error_share"] = result.n * result.rmse**2 / data.squared.sum()
    result["relative_error_share"] = result.n * result.mre / data.relative.sum()
    result.to_csv(ROOT / "test_results.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    score()
