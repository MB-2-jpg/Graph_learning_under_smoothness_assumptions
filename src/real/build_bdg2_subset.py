"""BDG2 subset in the layout of the GoiEner file: one row per hour of the 52 ISO weeks of 2017,
one column per electricity meter, 20 meters from each of 5 sites that have coordinates.

Source: Building Data Genome 2 (Miller et al., Scientific Data 2020),
data/meters/cleaned/electricity_cleaned.csv and data/metadata/metadata.csv of
https://github.com/buds-lab/building-data-genome-project-2, saved in data/real/extension/bdg2/raw/:
    https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/meters/cleaned/electricity_cleaned.csv
    https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/metadata/metadata.csv
Site Lamb is left out: most of its meters repeat the same value for much of 2017.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BDG2 = ROOT / "data" / "real" / "extension" / "bdg2"
SITES = ["Bear", "Fox", "Hog", "Rat", "Robin"]
PER_SITE = 20
SEED = 0


def build():
    md = pd.read_csv(BDG2 / "raw" / "metadata.csv").set_index("building_id")
    e = pd.read_csv(BDG2 / "raw" / "electricity_cleaned.csv", parse_dates=["timestamp"],
                    index_col="timestamp")
    e = e.loc["2017-01-02":"2017-12-31"]                     # ISO weeks 1..52 of 2017
    assert len(e) == 52 * 168

    v = e.to_numpy()
    flat = np.r_[np.zeros((1, v.shape[1]), bool), np.diff(v, axis=0) == 0]
    ok = (e.isna().mean() < 0.01) & ((e == 0).mean() < 0.02) & (flat.mean(0) < 0.05) \
        & (e.std() > 0.05 * e.mean())
    rng = np.random.default_rng(SEED)
    cols = []
    for s in SITES:
        pool = sorted(c for c in e.columns[ok] if c.split("_")[0] == s)
        cols += sorted(rng.choice(pool, PER_SITE, replace=False))

    out = e[cols].interpolate(limit_direction="both")
    iso = out.index.isocalendar()
    slot = [f"2017-W{w:02d}-{d}-{h:02d}" for w, d, h in zip(iso.week, iso.day, out.index.hour)]
    out.insert(0, "iso_slot", slot)
    out.to_csv(BDG2 / "bdg2_2017_100_electricity.csv", index=False, float_format="%.4g")

    keep = ["site_id", "primaryspaceusage", "sub_primaryspaceusage", "sqm", "lat", "lng", "timezone"]
    md.loc[cols, keep].rename_axis("meter").to_csv(BDG2 / "bdg2_2017_100_metadata.csv")
    return out, md.loc[cols, keep]


if __name__ == "__main__":
    out, meta = build()
    print(out.shape)
    print(meta.groupby(["site_id", "primaryspaceusage"]).size())
