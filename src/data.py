"""
Data loading and feature engineering for the manufacturing defect project.

Dataset: AI4I 2020 Predictive Maintenance Dataset (UCI ML Repository, id 601)
    Matzka, S. (2020). "Explainable Artificial Intelligence for Predictive
    Maintenance Applications". Third International Conference on Artificial
    Intelligence for Industries (AI4I).
    https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Loading order:
    1. data/ai4i2020.csv if it already exists
    2. download from the UCI repository (saved to data/ai4i2020.csv)
    3. offline fallback: rebuild a dataset of the same shape using the
       generation rules published by the dataset authors
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "ai4i2020.csv"
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)

# Short, code-friendly column names
RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rot_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
}

FAILURE_MODES = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "RNF": "Random Failure",
}

# Features fed to the models
RAW_FEATURES = [
    "type_code", "air_temp_k", "process_temp_k",
    "rot_speed_rpm", "torque_nm", "tool_wear_min",
]
ENGINEERED_FEATURES = ["temp_diff_k", "power_w", "strain_min_nm"]
MODEL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

FEATURE_LABELS = {
    "type_code": "Product quality (L/M/H)",
    "air_temp_k": "Air temperature [K]",
    "process_temp_k": "Process temperature [K]",
    "rot_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
    "temp_diff_k": "Process − air temp [K]",
    "power_w": "Mechanical power [W]",
    "strain_min_nm": "Tool strain (wear × torque)",
}

# Overstrain limits by product quality, as published with the dataset
OSF_LIMIT = {"L": 11_000, "M": 12_000, "H": 13_000}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _download_uci() -> pd.DataFrame:
    with urllib.request.urlopen(UCI_ZIP_URL, timeout=20) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        return pd.read_csv(zf.open(name))


def generate_ai4i_like(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Rebuild an AI4I-style dataset from the authors' published generation rules.

    Used only when the real CSV cannot be downloaded (e.g. offline).
    """
    rng = np.random.default_rng(seed)

    ptype = rng.choice(["L", "M", "H"], size=n, p=[0.5, 0.3, 0.2])
    product_id = [f"{t}{rng.integers(10000, 99999)}" for t in ptype]

    def random_walk(sd: float) -> np.ndarray:
        walk = np.cumsum(rng.normal(0, 1, n))
        return (walk - walk.mean()) / walk.std() * sd

    # Temperatures: random walks around 300 K (air) and ~310 K (process)
    air = 300 + random_walk(2.0)
    process = 310 + 0.6 * (air - 300) + random_walk(0.9) + rng.normal(0, 0.3, n)

    # Torque ~ N(40, 10); speed falls as torque rises (roughly constant power)
    z = rng.normal(0, 1, n)
    torque = np.clip(40 + 10 * z, 3.8, 76.6)
    speed = 1500 * np.exp(-0.115 * z + rng.normal(0, 0.04, n))
    speed = np.clip(speed, 1_168, 2_886).round()

    # Tool wear: quality variants H/M/L add 5/3/2 minutes per process.
    # The tool is replaced at a random point between 200 and 240 minutes.
    add = {"L": 2, "M": 3, "H": 5}
    wear = np.zeros(n)
    twf = np.zeros(n, dtype=int)
    current, limit = 0.0, rng.uniform(200, 240)
    for i, t in enumerate(ptype):
        current += add[t]
        if current >= limit:
            twf[i] = int(rng.random() < 0.55)  # replacement sometimes = failure
            wear[i] = current
            current, limit = 0.0, rng.uniform(200, 240)
        else:
            wear[i] = current

    df = pd.DataFrame({
        "UDI": np.arange(1, n + 1),
        "Product ID": product_id,
        "Type": ptype,
        "Air temperature [K]": air.round(1),
        "Process temperature [K]": process.round(1),
        "Rotational speed [rpm]": speed.astype(int),
        "Torque [Nm]": torque.round(1),
        "Tool wear [min]": wear.astype(int),
    })

    temp_diff = df["Process temperature [K]"] - df["Air temperature [K]"]
    p = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    strain = df["Tool wear [min]"] * df["Torque [Nm]"]

    df["TWF"] = twf
    df["HDF"] = ((temp_diff < 8.6) & (df["Rotational speed [rpm]"] < 1380)).astype(int)
    df["PWF"] = ((p < 3500) | (p > 9000)).astype(int)
    df["OSF"] = (strain > df["Type"].map(OSF_LIMIT)).astype(int)
    df["RNF"] = (rng.random(n) < 0.001).astype(int)
    df["Machine failure"] = df[["TWF", "HDF", "PWF", "OSF", "RNF"]].max(axis=1)
    return df


def load_raw() -> tuple[pd.DataFrame, str]:
    """Return the raw dataset and a short string describing where it came from."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        source = (
            "Rebuilt from published AI4I 2020 rules (offline fallback)"
            if (DATA_DIR / ".generated").exists()
            else "AI4I 2020 (UCI) – local copy"
        )
        return df, source
    try:
        df = _download_uci()
        df.to_csv(CSV_PATH, index=False)
        return df, "AI4I 2020 (UCI) – downloaded"
    except Exception:
        df = generate_ai4i_like()
        df.to_csv(CSV_PATH, index=False)
        (DATA_DIR / ".generated").touch()
        return df, "Rebuilt from published AI4I 2020 rules (offline fallback)"


# --------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physics-based features that map to the known failure mechanisms."""
    out = df.copy()
    out["type_code"] = out["type"].map({"L": 0, "M": 1, "H": 2})
    out["temp_diff_k"] = out["process_temp_k"] - out["air_temp_k"]
    out["power_w"] = out["torque_nm"] * out["rot_speed_rpm"] * 2 * np.pi / 60
    out["strain_min_nm"] = out["tool_wear_min"] * out["torque_nm"]
    return out


def failure_mode_label(row: pd.Series) -> str:
    """Single label summarising the failure mode(s) of one record."""
    modes = [m for m in FAILURE_MODES if row[m] == 1]
    if not modes:
        return "No failure" if row["machine_failure"] == 0 else "Unlabelled"
    if len(modes) > 1:
        return "Multiple"
    return modes[0]


def load_dataset() -> tuple[pd.DataFrame, str]:
    raw, source = load_raw()
    df = raw.rename(columns=RENAME)
    df = add_features(df)
    df["failure_mode"] = df.apply(failure_mode_label, axis=1)
    return df, source


if __name__ == "__main__":
    data, src = load_dataset()
    print(f"Source: {src}")
    print(f"Rows: {len(data):,}   Failure rate: {data['machine_failure'].mean():.2%}")
    print(data["failure_mode"].value_counts())
