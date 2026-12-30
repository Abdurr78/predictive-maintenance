"""Rolling features that use only current and past readings."""
from src.config import SENSORS


def build_features(df):
    df = df.copy()
    df[SENSORS] = df.groupby("machine_id")[SENSORS].ffill()
    grouped = df.groupby("machine_id")[SENSORS]
    for window in (3, 7):
        roll = grouped.rolling(window, min_periods=1)
        mean = roll.mean().reset_index(level=0, drop=True)
        std = roll.std().reset_index(level=0, drop=True)
        for s in SENSORS:
            df[f"{s}_mean{window}"] = mean[s]
            df[f"{s}_std{window}"] = std[s]
    for s in SENSORS:
        df[f"{s}_change7"] = df.groupby("machine_id")[s].diff(7)
    return df


def feature_columns(df):
    return [c for c in df.columns
            if c not in ("machine_id", "day", "failure", "label")]
