"""One observation per sale, with separate rules for land and buildings."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["id_mutation", "numero_disposition"]
PRICE = "valeur_fonciere"
# Land-use codes for crops, meadows, vines and moors.
FARM = ["T", "P", "PA", "PC", "PE", "PH", "VI", "VE", "L", "LB"]
LOTS = [f"lot{i}_numero" for i in range(1, 6)]
CARREZ = [f"lot{i}_surface_carrez" for i in range(1, 6)]
TEXT = KEY + ["date_mutation", "nature_mutation", "id_parcelle", "code_commune",
              "code_postal", "adresse_code_voie", "code_nature_culture",
              "code_nature_culture_speciale"] + LOTS
NUMBERS = ["surface_reelle_bati", "surface_terrain", "nombre_pieces_principales",
           "nombre_lots", "code_type_local", "latitude", "longitude"] + CARREZ


def read_sales(path, training=False):
    # Keep leading zeros. The prediction path never even reads the price.
    columns = TEXT + NUMBERS
    if training:
        columns = columns + [PRICE]
    df = pd.read_csv(path, usecols=columns, dtype={c: str for c in TEXT}, low_memory=False)
    return df.loc[df.nature_mutation == "Vente"].copy()


def bundle_rows(df):
    # A house on land with several uses can appear once for each use.
    # A lot number or a different parcel can distinguish otherwise identical units.
    parcel = KEY + ["id_parcelle"]
    units = df.loc[df.code_type_local.notna()].drop_duplicates(
        parcel + ["code_type_local", "surface_reelle_bati", "nombre_pieces_principales"] + LOTS
    ).copy()
    units["house"] = (units.code_type_local == 1).astype(int)
    units["flat"] = (units.code_type_local == 2).astype(int)
    units["annex"] = (units.code_type_local == 3).astype(int)
    units["business"] = (units.code_type_local == 4).astype(int)
    buildings = units.groupby(KEY, sort=False).agg(
        built=("surface_reelle_bati", "sum"), largest=("surface_reelle_bati", "max"),
        rooms=("nombre_pieces_principales", "sum"), house=("house", "sum"),
        flat=("flat", "sum"), annex=("annex", "sum"), business=("business", "sum")
    )

    plots = df.loc[df.surface_terrain.notna()].drop_duplicates(
        parcel + ["code_nature_culture", "code_nature_culture_speciale", "surface_terrain"]
    ).copy()
    plots["building_land"] = plots.surface_terrain.where(plots.code_nature_culture == "AB", 0)
    plots["ground"] = plots.surface_terrain.where(plots.code_nature_culture == "S", 0)
    # A garden, a forest and a field sell for very different prices per square metre.
    culture = plots.code_nature_culture.fillna("")
    plots["garden"] = plots.surface_terrain.where(culture.isin(["J", "AG"]), 0)
    plots["wood"] = plots.surface_terrain.where(culture.str.startswith("B"), 0)
    plots["farm"] = plots.surface_terrain.where(culture.isin(FARM), 0)
    uses = ["surface_terrain", "building_land", "ground", "garden", "wood", "farm"]
    land = plots.groupby(KEY, sort=False)[uses].sum()

    # Count the same measured lot once even if it appears in different columns.
    areas = []
    for number, area in zip(LOTS, CARREZ):
        part = df.loc[df[area].notna(), parcel + [number, area]]
        areas.append(part.rename(columns={number: "lot", area: "carrez"}))
    measured = pd.concat(areas).drop_duplicates(parcel + ["lot", "carrez"])
    measured = measured.groupby(KEY, sort=False).carrez.sum()

    groups = df.groupby(KEY, sort=False)
    base = groups.agg(rows=("id_parcelle", "size"), parcels=("id_parcelle", "nunique"),
                      lots=("nombre_lots", "max"), date=("date_mutation", "first"))
    # Use the location of the largest building, or the largest plot for bare land.
    address = ["code_commune", "code_postal", "adresse_code_voie", "longitude", "latitude"]
    main = df.sort_values(["surface_reelle_bati", "surface_terrain", "id_parcelle"],
                          ascending=[False, False, True]).drop_duplicates(KEY)
    data = base.join(main.set_index(KEY)[address]).join([buildings, land, measured])
    data["street"] = data.code_commune + "-" + data.adresse_code_voie
    data["missing_location"] = data.latitude.isna().astype(int)
    data = data.fillna({"code_commune": "?", "code_postal": "?", "street": "?"})
    data = data.fillna(0)
    data["kind"] = "No recorded unit"
    data.loc[data.annex > 0, "kind"] = "Annex only"
    data.loc[data.house > 0, "kind"] = "House"
    data.loc[data.flat > 0, "kind"] = "Apartment"
    data.loc[(data.flat > 0) & (data.house > 0), "kind"] = "House and apartment"
    data.loc[data.business > 0, "kind"] = "Includes business"
    return data
