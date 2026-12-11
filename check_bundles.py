"""Small checks for repeated prices, plots, lots and separate dispositions."""
import pandas as pd
from prepare import TEXT, NUMBERS, KEY, PRICE, bundle_rows


def check():
    rows = pd.DataFrame(index=range(5), columns=TEXT + NUMBERS)
    rows["id_mutation"] = "2025-1"
    rows["numero_disposition"] = ["000001"] * 4 + ["000002"]
    rows["date_mutation"] = "2025-01-07"
    rows["adresse_code_voie"] = "0010"
    rows["code_postal"] = "01550"
    rows["code_commune"] = "01158"
    rows["id_parcelle"] = ["A", "B", "B", "B", "C"]
    rows["code_nature_culture"] = ["J", "S", "S", "J", "S"]
    rows["surface_terrain"] = [78, 133, 133, 12, 133]
    rows["code_type_local"] = [None, 3, 1, 1, None]
    rows["surface_reelle_bati"] = [None, 0, 111, 111, None]
    rows["nombre_pieces_principales"] = [None, 0, 5, 5, None]
    rows["lot1_numero"] = [None, None, "01", "01", None]
    rows["lot1_surface_carrez"] = [None, None, 100, 100, None]
    rows[NUMBERS] = rows[NUMBERS].astype(float)
    rows[PRICE] = [468000] * 4 + [75000]
    bundles = bundle_rows(rows)
    assert len(bundles) == 2 and bundles.index.names == KEY
    first = bundles.loc[("2025-1", "000001")]
    assert first.surface_terrain == 223 and first.built == 111 and first.rooms == 5
    assert first.parcels == 2 and first.house == 1 and first.annex == 1
    assert first.carrez == 100 and PRICE not in bundles
    assert bundles.loc[("2025-1", "000002"), "built"] == 0
    pd.testing.assert_frame_equal(bundles.sort_index(), bundle_rows(
        rows.drop(columns=PRICE).iloc[::-1]).sort_index())
    print("Bundle checks passed.")


if __name__ == "__main__":
    check()
