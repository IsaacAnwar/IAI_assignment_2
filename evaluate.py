"""Read the original DVF columns and write one prediction per sale bundle."""
import joblib
from features import features
from prepare import ROOT, bundle_rows, read_sales


def evaluate():
    model, columns, tables = joblib.load(ROOT / "model.joblib")
    # Sum the trees in a fixed order so rounding to cents is reproducible.
    model.set_params(n_jobs=1)
    sales = read_sales(ROOT / "test.csv")
    bundles = bundle_rows(sales)
    x = features(bundles, tables)
    result = bundles.index.to_frame(index=False)
    result["prediction"] = model.predict(x[columns])
    result.to_csv(ROOT / "predictions.csv", index=False, float_format="%.2f")
    print(f"Wrote {len(result):,} predictions.")


if __name__ == "__main__":
    evaluate()
