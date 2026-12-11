"""Prepare the fixed 2025 split and export the original December rows."""
import pandas as pd
from prepare import ROOT, KEY, PRICE, read_sales, bundle_rows

SOURCE = ROOT / "dvf.csv.gz"


def prepare():
    rows = read_sales(SOURCE, training=True)
    by_key = rows.groupby(KEY, sort=False)[PRICE]
    assert by_key.nunique(dropna=False).max() == 1
    price = by_key.first()
    print("Vente rows, bundles, missing price, below, above:", len(rows), len(price),
          price.isna().sum(), (price < 30000).sum(), (price > 1000000).sum())
    rows = rows[rows[PRICE].between(30000, 1000000)].copy()
    assert rows.groupby("id_mutation").date_mutation.nunique().max() == 1
    test = rows.date_mutation >= "2025-12-01"
    test_ids = rows.index[test]
    print("Eligible rows, December rows:", len(rows), len(test_ids))
    # Read in chunks to preserve the original strings and column order.
    with (ROOT / "test.csv").open("w", encoding="utf-8", newline="") as out:
        for i, block in enumerate(pd.read_csv(SOURCE, dtype=str, chunksize=100000)):
            block.loc[block.index.isin(test_ids)].to_csv(out, index=False, header=(i == 0))

    dev = bundle_rows(rows.loc[~test])
    dev[PRICE] = price.reindex(dev.index)
    assert dev[PRICE].notna().all()
    print("Development bundles:", len(dev))
    print(pd.crosstab(dev.kind, dev.date < "2025-07-01"))
    print(dev.describe().T.to_string())
    dev.to_pickle(ROOT / "development.pkl")


if __name__ == "__main__":
    prepare()
