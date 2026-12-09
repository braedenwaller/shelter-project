from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAYS = ROOT / "data" / "processed" / "stays.parquet"

LONG_STAY_DAYS = 30
TRAIN_END_YEAR = 2022
VALID_YEAR = 2023
TEST_START_YEAR = 2024

CAT_FEATURES = ["species", "intake_type", "intake_condition_raw", "sex", "fixed_at_intake",
                "primary_breed", "primary_color", "month"]
NUM_FEATURES = ["log_age", "is_mix", "black", "owner_name", "repeat_visit"]
EXTRA_FEATURES = ["in_care", "intake_year", "shelter_name", "species_age"]


def animals_in_care(stays):
    end = stays["outcome_dt"].copy()
    stale = end.isna() & (stays["intake_dt"] < pd.Timestamp(f"{TEST_START_YEAR}-01-01"))
    end[stale] = stays.loc[stale, "intake_dt"] + pd.Timedelta(days=365)
    starts = np.sort(stays["intake_dt"].to_numpy())
    ends = np.sort(end.dropna().to_numpy())
    t = stays["intake_dt"].to_numpy()
    return np.searchsorted(starts, t, side="left") - np.searchsorted(ends, t, side="left")


def long_stay_label(stays, days=LONG_STAY_DAYS):
    closed = stays["has_outcome"]
    label = np.where(closed, stays["los_days"] > days,
                     np.where(stays["los_lower_bound_days"] > days, True, np.nan))
    return pd.Series(label, index=stays.index, dtype="float")


def add_features(stays):
    df = stays.copy()
    df["log_age"] = np.log1p(df["age_days"])
    df["is_mix"] = df["is_mix"].astype(int)
    df["black"] = df["primary_color"].str.startswith("Black").astype(int)
    df["owner_name"] = (df["name_type"] == "Owner or tag name").astype(int)
    df["shelter_name"] = (df["name_type"] == "Shelter-given name").astype(int)
    df["repeat_visit"] = (df["stay_number"] > 1).astype(int)
    df["month"] = df["intake_month"].astype(str)
    df["species_age"] = df["species"] + " " + df["age_group"]
    df["in_care"] = animals_in_care(df)
    df["long_stay"] = long_stay_label(df)
    return df


def load_model_table():
    df = add_features(pd.read_parquet(STAYS))
    as_of = df["outcome_dt"].max().normalize()
    df = df[df["long_stay"].notna()].copy()
    df["long_stay"] = df["long_stay"].astype(int)
    df["split"] = np.select(
        [df["intake_year"] <= TRAIN_END_YEAR, df["intake_year"] == VALID_YEAR,
         (df["intake_year"] >= TEST_START_YEAR) & (df["intake_dt"] <= as_of - pd.Timedelta(days=LONG_STAY_DAYS))],
        ["train", "valid", "test"], "excluded")
    return df, as_of
