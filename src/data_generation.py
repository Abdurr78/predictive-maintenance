"""Simulate daily sensor readings for machines that wear out, fail and get repaired."""
import numpy as np
import pandas as pd

from src.config import HORIZON, N_DAYS, N_MACHINES, SEED


def simulate_machine(machine_id, rng):
    total = N_DAYS + HORIZON  # extra days so every kept row has a known label
    base = rng.normal([70, 3.0, 100, 1500], [3, 0.3, 4, 40])
    life, age = rng.integers(30, 90), rng.integers(0, 30)
    rows = []
    for day in range(total):
        wear = max(0, age / life - 0.6) / 0.4  # 0 = healthy, 1 = failing
        noise = rng.normal(0, [2.5, 0.35, 3, 35])
        effect = np.array([9, 1.6, -8, -60]) * wear**2
        temp, vib, pres, rpm = base + effect + noise
        # random sudden failures make the problem less predictable
        failed = age >= life or rng.random() < 0.002
        rows.append((machine_id, day, age, temp, vib, pres, rpm, int(failed)))
        age += 1
        if failed:
            life, age = rng.integers(30, 90), 0
    return rows


def generate_data():
    rng = np.random.default_rng(SEED)
    cols = ["machine_id", "day", "days_since_repair", "temperature",
            "vibration", "pressure", "rpm", "failure"]
    rows = [r for m in range(N_MACHINES) for r in simulate_machine(m, rng)]
    df = pd.DataFrame(rows, columns=cols)

    # label = 1 if a failure happens in the next HORIZON days
    df["label"] = df.groupby("machine_id")["failure"].transform(
        lambda s: s[::-1].rolling(HORIZON, min_periods=1).max()[::-1].shift(-1))
    df = df[df["day"] < N_DAYS].copy()
    df["label"] = df["label"].astype(int)

    # a few missing readings, like real sensors
    for col in ["temperature", "vibration", "pressure", "rpm"]:
        df.loc[rng.random(len(df)) < 0.01, col] = np.nan
    return df.reset_index(drop=True)
