import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from prepare import PRICE

BASIC = ["built", "rooms", "house", "flat", "annex", "business", "surface_terrain",
         "largest", "lots", "carrez", "rows", "parcels", "building_land", "ground",
         "garden", "wood", "farm", "latitude", "longitude", "missing_location"]
AREA = ["post_mean", "town_sales", "post_m2", "town_m2", "street_m2",
        "post_estimate", "town_estimate", "street_estimate"]
NEARBY = ["near_m2", "near_estimate", "similar_m2", "similar_estimate",
          "similar_price", "near_distance"]

LOCATIONS = {"post": "code_postal", "town": "code_commune", "street": "street"}
GROUPS = {"House": "house", "House and apartment": "house", "Apartment": "flat",
          "Annex only": "annex", "Includes business": "business", "No recorded unit": "land"}
CANDIDATES = 50
SIMILAR = 10


def coordinates(data):
    east = data.longitude * 111.2 * np.cos(np.radians(data.latitude))
    return np.c_[data.latitude * 111.2, east]


def size(data, group):
    if group == "land":
        area = data.surface_terrain
    elif group == "annex":
        area = pd.Series(1.0, index=data.index)
    else:
        area = data.built
    return area.clip(lower=1).to_numpy(float)


def reference_tables(early):
    tables = {}
    homes = early[early.kind.isin(["House", "Apartment"]) & (early.built > 0)].copy()
    homes["unit_price"] = homes[PRICE] / homes.built
    for name, col in LOCATIONS.items():
        valid = homes[homes[col] != "?"]
        tables[name] = valid.groupby([col, "kind"]).unit_price.median()
    tables["mean"] = early.groupby("code_postal")[PRICE].mean()
    tables["overall"] = early[PRICE].mean()
    tables["sales"] = early.groupby("code_commune").size() / early.date.str[:7].nunique()

    tables["nearby"] = {}
    for group in set(GROUPS.values()):
        sales = early[(early.kind.map(GROUPS) == group) & (early.missing_location == 0)]
        if group in ["house", "flat", "business"]:
            sales = sales[sales.built > 0]
        if group == "land":
            sales = sales[sales.surface_terrain > 0]
        tables["nearby"][group] = (coordinates(sales).astype("float32"),
                                   size(sales, group).astype("float32"),
                                   sales[PRICE].to_numpy("float32"))
    return tables


def nearby_prices(data, group, tables):
    where, areas, prices = tables["nearby"][group]
    search = NearestNeighbors(n_neighbors=CANDIDATES, algorithm="kd_tree").fit(where)
    distance, found = search.kneighbors(coordinates(data))
    own = size(data, group)
    unit = (prices / areas)[found]
    near = np.median(unit[:, :SIMILAR], axis=1)
    gap = np.abs(np.log(areas[found] / own[:, None]))
    gap = gap + 0.3 * distance / (distance[:, -1:] + 0.1)
    best = np.argsort(gap, axis=1)[:, :SIMILAR]
    similar = np.median(np.take_along_axis(unit, best, 1), axis=1)
    similar_price = np.median(np.take_along_axis(prices[found], best, 1), axis=1)
    return np.c_[near, near * own, similar, similar * own, similar_price,
                 distance[:, SIMILAR - 1]]


def features(data, tables):
    x = data[BASIC].copy()
    x["post_mean"] = data.code_postal.map(tables["mean"]).fillna(tables["overall"])
    x["town_sales"] = data.code_commune.map(tables["sales"]).fillna(0)
    for name, col in LOCATIONS.items():
        table = tables[name].rename(name + "_m2").reset_index()
        merged = data[[col, "kind"]].merge(table, on=[col, "kind"], how="left")
        x[name + "_m2"] = merged[name + "_m2"].fillna(0).to_numpy()
        x[name + "_estimate"] = x[name + "_m2"] * x.built
    nearby = pd.DataFrame(0.0, index=data.index, columns=NEARBY)
    groups = data.kind.map(GROUPS)
    for group in groups.unique():
        rows = (groups == group).to_numpy()
        nearby.loc[rows] = nearby_prices(data[rows], group, tables)
    return pd.concat([x, nearby], axis=1)[BASIC + AREA + NEARBY].astype("float32")
