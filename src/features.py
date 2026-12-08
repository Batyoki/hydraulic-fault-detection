"""Load the ZeMA hydraulic test-rig data and turn each 60 s cycle into a feature row.

17 sensors at three rates (100 Hz pressure/power, 10 Hz flow, 1 Hz temperature,
vibration and derived efficiency values). Every sensor is block-averaged onto a
common 1 Hz grid (60 points per cycle) for shape features; the high-rate
sensors additionally get RMS, peak-to-peak and FFT band energies from the raw
signal.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "features.pkl"

SENSORS = {  # name -> sample rate (Hz)
    "PS1": 100, "PS2": 100, "PS3": 100, "PS4": 100, "PS5": 100, "PS6": 100, "EPS1": 100,
    "FS1": 10, "FS2": 10,
    "TS1": 1, "TS2": 1, "TS3": 1, "TS4": 1, "VS1": 1, "CE": 1, "CP": 1, "SE": 1,
}
GROUPS = {
    "pressure": ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6"],
    "motor_power": ["EPS1"],
    "flow": ["FS1", "FS2"],
    "temperature": ["TS1", "TS2", "TS3", "TS4"],
    "vibration": ["VS1"],
    "virtual (CE, CP, SE)": ["CE", "CP", "SE"],
}
TARGETS = {
    "cooler": {3: "close to total failure", 20: "reduced efficiency", 100: "full efficiency"},
    "valve": {100: "optimal", 90: "small lag", 80: "severe lag", 73: "close to total failure"},
    "pump_leak": {0: "no leakage", 1: "weak leakage", 2: "severe leakage"},
    "accumulator": {130: "optimal", 115: "slightly reduced", 100: "severely reduced",
                    90: "close to total failure"},
}
SEGMENTS = 6  # 10 s segments per 60 s cycle
BANDS = 4


def read_sensor(name: str) -> np.ndarray:
    return pd.read_csv(RAW / f"{name}.txt", sep="\t", header=None).to_numpy(dtype=np.float64)


def read_profile() -> pd.DataFrame:
    p = pd.read_csv(RAW / "profile.txt", sep="\t", header=None)
    p.columns = ["cooler", "valve", "pump_leak", "accumulator", "stable"]
    return p


def to_1hz(x: np.ndarray, rate: int) -> np.ndarray:
    """(cycles, 60*rate) -> (cycles, 60) by block averaging."""
    return x.reshape(x.shape[0], 60, rate).mean(axis=2) if rate > 1 else x


def sensor_features(name: str, x: np.ndarray, rate: int) -> pd.DataFrame:
    g = to_1hz(x, rate)
    t = np.arange(g.shape[1]) - (g.shape[1] - 1) / 2
    f = {
        "mean": g.mean(1), "std": g.std(1), "min": g.min(1), "max": g.max(1),
        "slope": (g * t).sum(1) / (t ** 2).sum(),
        "skew": np.nan_to_num(skew(g, axis=1)), "kurt": np.nan_to_num(kurtosis(g, axis=1)),
    }
    for i, seg in enumerate(np.array_split(g, SEGMENTS, axis=1)):
        f[f"seg{i}"] = seg.mean(1)
    if rate > 1:  # raw high-rate signal
        xc = x - x.mean(1, keepdims=True)
        f["rms"] = np.sqrt((xc ** 2).mean(1))
        f["p2p"] = x.max(1) - x.min(1)
        spec = np.abs(np.fft.rfft(xc, axis=1)) ** 2
        spec = spec[:, 1:]
        tot = spec.sum(1) + 1e-12
        for i, band in enumerate(np.array_split(spec, BANDS, axis=1)):
            f[f"band{i}"] = band.sum(1) / tot
    return pd.DataFrame({f"{name}_{k}": v for k, v in f.items()})


def build_features(use_cache=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    prof = read_profile()
    if use_cache and CACHE.exists():
        return pd.read_pickle(CACHE), prof
    blocks = []
    for name, rate in SENSORS.items():
        x = read_sensor(name)
        assert x.shape == (len(prof), 60 * rate), (name, x.shape)
        blocks.append(sensor_features(name, x, rate))
        print(f"  {name:5s} {rate:>3d} Hz  {x.shape[1]:>5d} samples/cycle")
    X = pd.concat(blocks, axis=1)
    X.to_pickle(CACHE)
    return X, prof


def sensor_of(col: str) -> str:
    return col.split("_")[0]
