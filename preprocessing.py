"""Shared preprocessing for training (train.py) and inference (app.py).

Keeping this logic in a single module ensures the Streamlit app transforms a
booking exactly the way the training data was transformed.
"""

import pandas as pd

TARGET = "is_canceled"

# Columns removed before modeling:
# - reservation_status, reservation_status_date, assigned_room_type: leak the target
# - arrival_date_year: would bias the model towards past years
# - agent, company: high cardinality / mostly missing
DROP_COLUMNS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "arrival_date_year",
    "agent",
    "company",
]

CATEGORICAL_COLUMNS = [
    "hotel",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

UNKNOWN_COUNTRY = "Unknown"


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, row-level cleaning (no statistics learned from the data)."""
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns]).copy()

    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna(UNKNOWN_COUNTRY)

    # Remove invalid bookings
    df = df[(df["adults"] != 0) & (df["children"] != 10) & (df["babies"] != 10)]

    # Month name -> 1..12
    if df["arrival_date_month"].dtype == object:
        df["arrival_date_month"] = df["arrival_date_month"].map(
            {m: i + 1 for i, m in enumerate(MONTHS)}
        )
    df["arrival_date_month"] = df["arrival_date_month"].astype(int)

    return df.reset_index(drop=True)


def apply_fitted_transforms(
    X: pd.DataFrame,
    country_freq_map: dict,
    default_country_freq: float,
    adr_median: float,
) -> pd.DataFrame:
    """Apply the statistics learned on the training set (adr median, country frequencies)."""
    X = X.copy()
    X.loc[X["adr"] < 0, "adr"] = adr_median
    X["country_encoded"] = (
        X["country"].map(country_freq_map).fillna(default_country_freq).astype(float)
    )
    return X.drop(columns=["country"])
