"""Prepare a clean hydropower dataset that fits our schema."""

import sys
from typing import TYPE_CHECKING, Any

import _schemas
import _utils
import geopandas as gpd
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    snakemake: Any


def _technology(gem_df: pd.DataFrame, tech_mapping: dict[str, str]) -> pd.Series:
    """Remap technology names, cleaning CCS specifics and inconsistencies."""
    return gem_df["plant_type"].fillna("unknown").apply(lambda x: tech_mapping[x])


def _positive(gem_df: pd.DataFrame, column: str) -> pd.Series:
    """Values above zero, NaN otherwise (GloHydroRes uses -99 for missing data)."""
    return gem_df[column].where(gem_df[column] > 0, np.nan)


def _reservoir_km3(gem_df: pd.DataFrame) -> pd.Series:
    """Get reservoir volume if available."""
    return gem_df["res_vol_km3"].where(gem_df["res_vol_km3"] >= 0, np.nan)


def main():
    """Prepare a cleaned hydropower dataset."""
    raw_df = pd.read_csv(snakemake.input.glohydrores_path)
    technology_mapping = snakemake.params.technology_mapping
    crs = snakemake.params.geo_crs

    raw_df = raw_df.dropna(subset=["capacity_mw", "plant_lon", "plant_lat"])
    hydro_df = gpd.GeoDataFrame(
        {
            "powerplant_id": raw_df["ID"].apply(lambda x: "GloHydroRes_" + x),
            "name": raw_df["name"],
            "category": "hydropower",
            "technology": _technology(raw_df, technology_mapping),
            "output_capacity_mw": raw_df["capacity_mw"],
            "start_year": raw_df["year"],
            "end_year": np.nan,
            "status": "operating",
            "geometry": _utils.get_point_col(raw_df, "plant_lon", "plant_lat", crs),
            "reservoir_km3": _reservoir_km3(raw_df),
            "reservoir_area_km2": _positive(raw_df, "res_area_km2"),
            "reservoir_depth_m": _positive(raw_df, "res_avg_depth_m"),
            "dam_height_m": _positive(raw_df, "dam_height_m"),
            "head_m": _positive(raw_df, "head_m"),
            "dam_lon": raw_df["man_dam_lon"],
            "dam_lat": raw_df["man_dam_lat"],
        },
        crs=crs,
    )
    hydro_df = _utils.filter_noncontributing_powerplants(hydro_df)
    schema = _schemas.build_schema(technology_mapping, "prepare")
    schema.validate(hydro_df).to_parquet(snakemake.output.output_path)


if __name__ == "__main__":
    sys.stderr = open(snakemake.log[0], "w", buffering=1)
    main()
