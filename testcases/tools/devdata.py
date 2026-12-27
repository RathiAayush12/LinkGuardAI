"""Development datasets. Labels stay in memory; the submitted test set is never used here."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "models"), str(Path(__file__).resolve().parent)]

from generator import COLUMNS, randomised, generate  # noqa: E402
from linkguard.features import Table, extract  # noqa: E402

SEEN = ("shared_account", "device_reuse", "sim_rotation")
SPLITS = {
    "A": (range(1000, 1010), SEEN),        # application model
    "C": (range(6000, 6040), SEEN),        # cut model: structure only, extra contamination
    "B": (range(2000, 2006), SEEN),        # calibration, hybrid score and ring model
    "V": (range(3000, 3006), SEEN),        # every selection and threshold
    "H": (range(4000, 4004), ("burst",)),  # held out: evaluated once the model is frozen
    "T": (range(5000, 5006), SEEN + ("burst",)),  # fresh report data, also after the freeze
}


class Data:
    def __init__(self, df, features=True):
        self.rows = df[COLUMNS].astype(str).to_dict("records")
        self.ids = [r["application_id"] for r in self.rows]
        self.kind, self.family = df["_kind"].tolist(), df["_family"].tolist()
        self.ring = df["_ring"].tolist()
        self.labels = {a: g for a, g in zip(self.ids, self.ring) if g}
        self.y = np.array([bool(g) for g in self.ring], dtype=int)
        self.table = Table(self.rows)
        if features:
            self.X, self.history = extract(self.rows, self.table)


def build(split, seed):
    if split == "C":
        return Data(generate(replace(randomised(seed, SEEN), mixing=0.6)), features=False)
    return Data(generate(randomised(seed, SPLITS[split][1])))


def load(splits="ABV", cache=None):
    """{split: [Data]}, built in parallel and optionally cached outside the submission."""
    import joblib
    jobs = [(s, k) for s in splits for k in SPLITS[s][0]]

    def one(s, k):
        path = Path(cache) / f"{s}{k}.joblib" if cache else None
        if path and path.exists():
            return joblib.load(path)
        d = build(s, k)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(d, path)
        return d
    done = joblib.Parallel(n_jobs=6)(joblib.delayed(one)(s, k) for s, k in jobs)
    out = {s: [] for s in splits}
    for (s, _), d in zip(jobs, done):
        out[s].append(d)
    return out
