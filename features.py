"""Local prices come only from the earlier reference period (Lyon practice)."""
import pandas as pd
from prepare import PRICE

BASIC = ["built", "rooms", "house", "flat", "annex", "business", "surface_terrain",
         "largest", "lots", "carrez", "rows", "parcels", "building_land", "ground",
         "latitude", "longitude", "missing_location"]
LOCATIONS = {"post": "code_postal", "town": "code_commune", "street": "street"}


def reference_tables(early):
    tables = {}
    homes = early[early.kind.isin(["House", "Apartment"]) & (early.built > 0)].copy()
    homes["unit_price"] = homes[PRICE] / homes.built
    # Keep houses and flats separate. Use the median to reduce the effect
    # of bundles where a small building comes with a lot of land.
    for name, col in LOCATIONS.items():
        valid = homes[homes[col] != "?"]
        tables[name] = valid.groupby([col, "kind"]).unit_price.median()
    tables["mean"] = early.groupby("code_postal")[PRICE].mean()
    tables["sales"] = early.groupby("code_commune").size()
    tables["overall"] = early[PRICE].mean()
    return tables


def features(data, tables):
    x = data[BASIC].copy()
    x["post_mean"] = data.code_postal.map(tables["mean"]).fillna(tables["overall"])
    x["town_sales"] = data.code_commune.map(tables["sales"]).fillna(0)
    for name, col in LOCATIONS.items():
        table = tables[name].rename(name + "_m2").reset_index()
        merged = data[[col, "kind"]].merge(table, on=[col, "kind"], how="left")
        x[name + "_m2"] = merged[name + "_m2"].fillna(0).to_numpy()
    # Zero means no comparable home. A street with only one sale can be noisy,
    # so we also give the model the broader municipality and postcode values.
    for name in ["post", "town"]:
        x[name + "_estimate"] = x[name + "_m2"] * x.built
    return x
