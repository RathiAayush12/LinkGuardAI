#!/usr/bin/env python3
"""Synthetic loan-application generator for PS-02 (original code, no personal data).

    python testcases/tools/generator.py --out testcases            # the submitted test set, seed 42
    python testcases/tools/generator.py --out DIR --seed 7 --meta DIR/meta.csv

Every rate below is an engineering assumption, not a statistic about real borrowers or fraud.
"""
import argparse
import random
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker
from indic_faker import IndicFaker

COLUMNS = ["application_id", "ts", "name", "dob", "pin_code", "device_id", "sim_hash",
           "payout_account_hash", "ifsc", "amount", "channel"]
FAMILIES = ("shared_account", "device_reuse", "sim_rotation", "burst")


@dataclass
class Config:
    total: int = 5000
    days: int = 90
    fraud_ratio: float = 0.07
    rings: int = 10
    seed: int = 42
    families: tuple = FAMILIES
    min_ring: int = 8
    slow_share: float = 0.4        # rings that spread over weeks instead of days
    stealth: float = 0.03          # ring members that share nothing: they cannot be linked
    local_pin: float = 0.35        # rings that use PIN codes from one area, as families do
    jitter: float = 0.35           # ring members that are a tweaked copy of an earlier identity
    mixing: float = 0.15           # service centres also used by a ring member; half as many
    #                                rings share an identifier with another ring
    benign: dict = field(default_factory=lambda: {
        # Shares of legitimate rows, by behaviour. What is left over applies once, alone.
        "repeat": 0.14, "family": 0.08, "agent": 0.04, "resale": 0.02})


# Districts outside the metros, as the first three digits of their PIN codes, and bank codes.
DISTRICTS = ("781 782 783 784 785 786 787 788 799 793 795 797 737 734 735 736 732 733 742 713 721 "
             "851 845 846 842 841 824 823 812 813 814 825 826 831 751 752 753 754 756 759 768 226 "
             "231 221 273 274 284 244 243 302 313 324 332 341 344 452 456 470 480 492 495 497 "
             "520 524 531 533 590 583 585 612 625 641 670 673 676 431 440 444 416").split()
BANKS = "SBIN PUNB BARB CNRB UBIN IDIB CBIN BKID IOBA UCBA HDFC ICIC UTIB KKBK FDRL".split()
AMOUNTS = [1000, 2000, 3000, 5000, 8000, 10000, 15000, 20000, 25000, 30000, 40000, 50000]
AMOUNT_P = np.array([7, 9, 11, 17, 11, 16, 9, 8, 4, 4, 2, 2]) / 100
HOUR_P = np.array([2, 1, 1, 1, 1, 2, 4, 6, 8, 10, 11, 11, 10, 9, 9, 9, 9, 10, 11, 12, 11, 9, 6, 3])
HOUR_P = HOUR_P / HOUR_P.sum()


class World:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.py = random.Random(cfg.seed)
        self.indic = [IndicFaker(language=x, seed=cfg.seed + k)
                      for k, x in enumerate(("hi", "bn", "ta", "te", "gu", "mr", "kn", "ml"))]
        self.faker = Faker("en_IN")
        self.faker.seed_instance(cfg.seed)
        self.start = datetime(2026, 9, 1)
        self.rows = []
        self.ring_ids = []             # identifiers of ring members, for contamination
        pins = {d + "%03d" % x for d in DISTRICTS for x in self.rng.integers(1, 100, 6)}
        self.pins = sorted(pins)
        w = self.rng.pareto(1.3, len(self.pins)) + 0.2      # a few towns apply far more often
        self.pin_p = w / w.sum()
        self.day_p = 1 + 0.25 * np.sin(np.arange(cfg.days) * 2 * np.pi / 30)
        self.day_p /= self.day_p.sum()

    # Building blocks ---------------------------------------------------------------------------
    def hexid(self, prefix=""):
        return prefix + "%016x" % self.py.getrandbits(64)

    def device(self):
        return self.hexid("d_")

    def pin(self):
        return str(self.rng.choice(self.pins, p=self.pin_p))

    def nearby(self, pin):
        return self.py.choice([p for p in self.pins if p[:3] == pin[:3]])

    def person(self, surname=None, pin=None):
        full = self.faker.name() if self.py.random() < 0.25 else self.py.choice(self.indic).name()
        parts = full.split()
        if surname:
            parts[-1] = surname
        age = 19 + 42 * self.rng.beta(1.6, 3.2)
        dob = date(2026, 9, 1) - timedelta(days=int(age * 365.25))
        return {"name": " ".join(parts), "dob": dob, "pin_code": pin or self.pin()}

    def tweak(self, p):
        """The same identity, slightly altered to get past exact matching."""
        parts = p["name"].split()
        k = self.py.randrange(len(parts))
        w = parts[k]
        how = self.py.randrange(4)
        if how == 0 and len(w) > 3:
            c = self.py.randrange(1, len(w) - 1)
            parts[k] = w[:c] + w[c + 1:]
        elif how == 1:
            parts[k] = w + w[-1]
        elif how == 2 and len(parts) > 1:
            parts[0] = parts[0][0] + "."
        elif len(w) > 3:
            c = self.py.randrange(1, len(w) - 2)
            parts[k] = w[:c] + w[c + 1] + w[c] + w[c + 2:]
        return dict(p, name=" ".join(parts), dob=p["dob"] + timedelta(self.py.choice((-2, -1, 0, 1, 2))))

    def when(self, day=None):
        d = self.rng.choice(self.cfg.days, p=self.day_p) if day is None else day
        h = self.rng.choice(24, p=HOUR_P)
        return self.start + timedelta(days=int(d), hours=int(h), seconds=int(self.rng.integers(3600)))

    def amount(self):
        return int(self.rng.choice(AMOUNTS, p=AMOUNT_P))

    def channel(self):
        return str(self.rng.choice(["android", "ios", "web"], p=[0.84, 0.06, 0.10]))

    def ifsc(self):
        return self.py.choice(BANKS) + "0%06d" % self.py.randrange(1000, 700000)

    def bundle(self):
        """One person's own device, SIM and payout account."""
        return {"device_id": self.device(), "sim_hash": self.hexid(),
                "payout_account_hash": self.hexid(), "ifsc": self.ifsc(), "channel": self.channel()}

    def emit(self, person, ids, ts, amount=None, kind="single", ring="", family=""):
        end = self.start + timedelta(days=self.cfg.days, seconds=-1)
        self.rows.append({**person, **ids, "dob": person["dob"].isoformat(),
                          "ts": min(max(ts, self.start), end),
                          "amount": amount or self.amount(),
                          "_kind": kind, "_ring": ring, "_family": family})

    # Legitimate behaviour ----------------------------------------------------------------------
    def benign(self, n):
        left = {k: int(n * v) for k, v in self.cfg.benign.items()}
        base = len(self.rows)
        while left["repeat"] > 1:
            left["repeat"] -= self.repeat_borrower(min(left["repeat"], 2 + self.rng.binomial(3, 0.3)))
        while left["family"] > 1:
            left["family"] -= self.family(min(left["family"], int(self.rng.integers(2, 6))))
        while left["agent"] > 7:
            left["agent"] -= self.agent(min(left["agent"], int(self.rng.integers(8, 36))))
        while left["resale"] > 1:
            left["resale"] -= self.resale()
        while len(self.rows) - base < n:
            self.emit(self.person(), self.bundle(), self.when())

    def repeat_borrower(self, n):
        p, ids, t = self.person(), self.bundle(), self.when(self.rng.integers(0, 50))
        for _ in range(n):
            self.emit(p, dict(ids), t, kind="repeat")
            t += timedelta(days=float(self.rng.exponential(18)) + 0.01)
            r = self.py.random()                      # people do change phone, number or bank
            if r < 0.08:
                ids["device_id"] = self.device()
            elif r < 0.14:
                ids["sim_hash"] = self.hexid()
            elif r < 0.20:
                ids["payout_account_hash"], ids["ifsc"] = self.hexid(), self.ifsc()
        return n

    def family(self, n):
        """Relatives on one phone; some also share a SIM or the household bank account."""
        head = self.person()
        surname, shared = head["name"].split()[-1], self.bundle()
        same_sim, same_account = self.py.random() < 0.5, self.py.random() < 0.35
        t, close = self.when(), self.py.random() < 0.3    # some apply on the same evening
        for k in range(n):
            p = head if k == 0 else self.person(surname if self.py.random() < 0.75 else None,
                                                head["pin_code"])
            ids = self.bundle()
            ids.update(device_id=shared["device_id"], channel=shared["channel"])
            if same_sim:
                ids["sim_hash"] = shared["sim_hash"]
            if same_account:
                ids.update(payout_account_hash=shared["payout_account_hash"], ifsc=shared["ifsc"])
            self.emit(p, ids, t, kind="family")
            t = t + timedelta(minutes=float(self.rng.exponential(60))) if close else self.when()
        return n

    def agent(self, n):
        """A service centre: one device, unrelated customers with their own SIMs and accounts."""
        dev, pin = self.device(), self.pin()
        if self.ring_ids and self.py.random() < self.cfg.mixing:
            dev = self.py.choice(self.ring_ids)["device_id"]
        channel = "web" if self.py.random() < 0.6 else "android"
        first = int(self.rng.integers(0, 45))
        length = int(self.rng.integers(5, self.cfg.days - first))
        for _ in range(n):
            ids = self.bundle()
            ids.update(device_id=dev, channel=channel)
            p = self.person(pin=pin if self.py.random() < 0.6 else self.nearby(pin))
            t = self.when(first + self.rng.integers(length)).replace(hour=int(self.rng.integers(9, 20)))
            self.emit(p, ids, t, kind="agent")
        return n

    def resale(self):
        """Two strangers linked by a second-hand phone or a recycled number."""
        a, b = self.bundle(), self.bundle()
        key = self.py.choice(("device_id", "sim_hash"))
        b[key] = a[key]
        d = int(self.rng.integers(0, 50))
        self.emit(self.person(), a, self.when(d), kind="resale")
        self.emit(self.person(), b, self.when(d + int(self.rng.integers(10, 40))), kind="resale")
        return 2

    # Fraud rings -------------------------------------------------------------------------------
    def ring_times(self, n, family):
        slow = self.py.random() < self.cfg.slow_share
        if family == "burst":
            waves = self.py.randint(2, 3) if slow else 1   # slow variant: a few separate waves
            starts = [self.when() for _ in range(waves)]
            hours = self.py.uniform(1, 8)
            t = [starts[k * waves // n] + timedelta(hours=self.py.uniform(0, hours)) for k in range(n)]
        elif slow:
            first, length = self.py.randint(0, 15), self.py.uniform(30, 70)
            t = [self.when(first + int(self.py.uniform(0, length))) for _ in range(n)]
        else:
            s, length = self.when(self.py.randint(0, self.cfg.days - 8)), self.py.uniform(0.3, 7)
            t = [s + timedelta(days=self.py.uniform(0, length)) for _ in range(n)]
        return sorted(t)

    def ring(self, label, family, n):
        rng, cfg = self.py, self.cfg
        area = self.pin() if rng.random() < cfg.local_pin else None
        amounts = rng.sample(AMOUNTS[3:], 3) if rng.random() < 0.4 else None
        reuse, per = rng.uniform(0.05, 0.3), rng.randint(5, 16)
        people, used, hub, left = [], [], None, 0
        for t in self.ring_times(n, family):
            if people and rng.random() < cfg.jitter:
                p = self.tweak(rng.choice(people))
            else:
                p = self.person(pin=self.nearby(area) if area else None)
            people.append(p)
            ids = self.bundle()
            if used and rng.random() < cfg.stealth:
                pass                                     # leaves no shared identifier at all
            elif family == "burst":
                if used:                                 # a web of weak links, no central hub
                    self.copy(ids, rng.choice(used), rng.choice(("device", "sim", "account")))
                used.append(ids)
            else:
                main = {"shared_account": "account", "device_reuse": "device",
                        "sim_rotation": "sim"}[family]
                others = [r for r in ("device", "sim", "account") if r != main]
                if left == 0:                            # move to a fresh hub, tied to the old one
                    if used:
                        self.copy(ids, rng.choice(used), rng.choice(others))
                    hub, left = ids, rng.randint(2, 5) if family == "sim_rotation" else per
                else:
                    self.copy(ids, hub, main)
                    if rng.random() < reuse:
                        self.copy(ids, rng.choice(used), rng.choice(others))
                left -= 1
                used.append(ids)
            if len(people) == 1 and self.ring_ids and rng.random() < cfg.mixing / 2:
                self.copy(ids, rng.choice(self.ring_ids), rng.choice(("device", "sim", "account")))
            self.emit(p, ids, t, rng.choice(amounts) if amounts else None, "ring", label, family)
        if rng.random() < 0.3:                           # an innocent buyer of one ring phone
            ids = self.bundle()
            ids["device_id"] = rng.choice(used)["device_id"]
            self.emit(self.person(), ids, self.when(), kind="bystander")
        self.ring_ids += used

    @staticmethod
    def copy(ids, source, relation):
        for c in {"device": ("device_id",), "sim": ("sim_hash",),
                  "account": ("payout_account_hash", "ifsc")}[relation]:
            ids[c] = source[c]


def generate(cfg):
    """DataFrame with the official columns, plus private _kind, _ring and _family columns."""
    w = World(cfg)
    fraud = round(cfg.total * cfg.fraud_ratio)
    if fraud < cfg.rings * cfg.min_ring:
        raise ValueError("too few fraud rows for %d rings" % cfg.rings)
    share = w.rng.dirichlet(np.full(cfg.rings, 3.0))
    sizes = cfg.min_ring + np.floor(share * (fraud - cfg.rings * cfg.min_ring)).astype(int)
    sizes[: fraud - sizes.sum()] += 1
    for k, n in enumerate(sizes):
        w.ring("R%d" % (k + 1), cfg.families[k % len(cfg.families)], int(n))
    w.benign(cfg.total - len(w.rows))
    w.py.shuffle(w.rows)                                  # position and id carry no information
    df = pd.DataFrame(w.rows)
    df["ts"] = [t.strftime("%Y-%m-%dT%H:%M:%S") for t in df["ts"]]
    df.insert(0, "application_id", ["A%05d" % (i + 1) for i in range(len(df))])
    return df[COLUMNS + ["_kind", "_ring", "_family"]]


def randomised(seed, families):
    """Development configuration with varied rates, so models do not fit one setting."""
    r = random.Random(seed)
    return replace(Config(), seed=seed, families=tuple(families), rings=r.randint(8, 18),
                   fraud_ratio=r.uniform(0.04, 0.09), min_ring=r.randint(4, 8),
                   slow_share=r.uniform(0.2, 0.7), jitter=r.uniform(0.1, 0.6),
                   local_pin=r.uniform(0.1, 0.6), stealth=r.uniform(0.0, 0.06),
                   mixing=r.uniform(0.0, 0.4),
                   benign={"repeat": r.uniform(0.08, 0.2), "family": r.uniform(0.04, 0.12),
                           "agent": r.uniform(0.01, 0.07), "resale": r.uniform(0.01, 0.04)})


def main():
    d = Config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--total", type=int, default=d.total)
    ap.add_argument("--days", type=int, default=d.days)
    ap.add_argument("--fraud-ratio", type=float, default=d.fraud_ratio)
    ap.add_argument("--rings", type=int, default=d.rings)
    ap.add_argument("--meta", help="also write attack-family metadata here (development only)")
    a = ap.parse_args()
    df = generate(Config(total=a.total, days=a.days, fraud_ratio=a.fraud_ratio, rings=a.rings,
                         seed=a.seed))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(index=False, lineterminator="\n", encoding="utf-8")
    df[COLUMNS].to_csv(out / "applications.csv", **kw)
    ring = df[df["_ring"] != ""]
    ring[["application_id", "_ring"]].rename(columns={"_ring": "ring_id"}).to_csv(
        out / "labels.csv", **kw)
    if a.meta:
        df[["application_id", "_kind", "_ring", "_family"]].to_csv(a.meta, **kw)
    print("%d rows, %d ring members" % (len(df), len(ring)))
    print(dict(Counter(df["_kind"])), ring.groupby(["_family", "_ring"]).size().to_dict())


if __name__ == "__main__":
    main()
