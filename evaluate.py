"""Read the original DVF columns and write one prediction per sale bundle."""
import joblib
import numpy as np
from features import features
from prepare import ROOT, bundle_rows, read_sales


def predict(x, models):
    """Average the forests after returning log prices to euros."""
    total = np.zeros(len(x))
    for model, columns, log in models:
        # Sum the trees in a fixed order so rounding to cents is reproducible.
        if hasattr(model, "n_jobs"):
            model.set_params(n_jobs=1)
        prediction = model.predict(x[columns])
        total += np.exp(prediction) if log else prediction
    return total / len(models)


def evaluate():
    models, tables = joblib.load(ROOT / "model.joblib")
    bundles = bundle_rows(read_sales(ROOT / "test.csv"))
    result = bundles.index.to_frame(index=False)
    result["prediction"] = predict(features(bundles, tables), models)
    result.to_csv(ROOT / "predictions.csv", index=False, float_format="%.2f")
    print(f"Wrote {len(result):,} predictions.")


if __name__ == "__main__":
    evaluate()
