"""Feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_MILES = 3958.8
EPOCH = pd.Timestamp("2025-01-01")
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(h))


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame
    date = out["date"]
    out["t_days"] = (date - EPOCH).dt.days.astype(float)
    out["month_in_quarter"] = (date.dt.month - 1) % 3 + 1
    # Rates climb steadily through the last month of every quarter (Mar, Jun, Sep)
    # and reset when the next quarter starts. ramp goes 0 -> 1 across that month.
    days_in_month = date.dt.days_in_month
    ramp = (date.dt.day - 1) / (days_in_month - 1)
    out["qend_ramp"] = np.where(out["month_in_quarter"] == 3, ramp, 0.0)
    return out


def add_lane_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame
    out["log_distance"] = np.log(out["distance"])
    out["crow_miles"] = haversine_miles(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["circuity"] = out["distance"] / out["crow_miles"]
    out["delta_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["delta_lon"] = out["delivery_lon"] - out["pickup_lon"]
    return out


def add_load_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame
    out["equipment"] = pd.Categorical(out["equipment"], categories=EQUIPMENT)
    out["equipment_code"] = out["equipment"].cat.codes
    out["log_market_index"] = np.log(out["market_index"])
    return out


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    add_calendar_features(out)
    add_lane_features(out)
    add_load_features(out)
    return out
