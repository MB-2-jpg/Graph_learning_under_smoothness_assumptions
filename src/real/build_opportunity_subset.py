# OPPORTUNITY Activity Recognition (Roggen et al. 2010, UCI, CC BY 4.0), subject 1, runs ADL1-ADL5, read from
# data/real/extension/opportunity/raw/S1-ADL{1..5}.dat:
# https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data" / "real" / "extension" / "opportunity"
SENSORS = {"HIP": 5, "BACK": 38, "LUA": 77, "RUA": 51, "LLA": 90, "RLA": 64, "LWR": 32, "L-SHOE": 109, "R-SHOE": 125}
FS_IN, STEP = 30, 2


def run(k):
    X = np.loadtxt(DIR / "raw" / f"S1-ADL{k}.dat")
    miss = np.stack([np.isnan(X[:, c - 1: c + 2]).any(1) for c in SENSORS.values()])
    acc = np.stack([np.linalg.norm(X[:, c - 1: c + 2], axis=1) for c in SENSORS.values()]) / 1000.0
    acc = pd.DataFrame(acc.T).interpolate(limit_direction="both").to_numpy().T
    dyn = acc - pd.DataFrame(acc.T).rolling(FS_IN, center=True, min_periods=1).mean().to_numpy().T
    T = dyn.shape[1] // STEP * STEP
    dyn = dyn[:, :T].reshape(len(SENSORS), -1, STEP).mean(2)
    loc, hl = X[:T:STEP, 243].astype(int), X[:T:STEP, 244].astype(int)
    miss = miss[:, :T].reshape(len(SENSORS), -1, STEP).any(2)
    return dyn.astype(np.float32), loc, hl, miss


def build():
    out = {"names": np.array(list(SENSORS)), "fs": FS_IN // STEP}
    for k in range(1, 6):
        out[f"X{k}"], out[f"loc{k}"], out[f"hl{k}"], out[f"miss{k}"] = run(k)
    np.savez_compressed(DIR / "opportunity_s1_adl.npz", **out)


if __name__ == "__main__":
    build()
