#!/usr/bin/env python3
"""Local validator for the PS-02 test set and scores.csv. Exits 1 if anything is wrong.

    python testcases/tools/validate.py [--dir testcases] [--scores scores.csv] [--format-only]
"""
import argparse
import csv
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

COLUMNS = ["application_id", "ts", "name", "dob", "pin_code", "device_id", "sim_hash",
           "payout_account_hash", "ifsc", "amount", "channel"]
ID = re.compile(r"[A-Za-z0-9_-]{1,40}")


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        return next(reader, []), list(reader)


def check_applications(path, rows_expected=5000):
    header, rows = read(path)
    if header != COLUMNS:
        return ["applications.csv: header must be exactly " + ",".join(COLUMNS)], []
    errors, ids, times = [], [], []
    if rows_expected and len(rows) != rows_expected:
        errors.append("applications.csv: %d rows, expected %d" % (len(rows), rows_expected))
    for n, r in enumerate(rows, 2):
        if len(r) != len(COLUMNS):
            errors.append("line %d: %d fields" % (n, len(r)))
            continue
        d = dict(zip(COLUMNS, r))
        ids.append(d["application_id"])

        def bad(field):
            errors.append("line %d: bad %s %r" % (n, field, d[field]))
        if not ID.fullmatch(d["application_id"]):
            bad("application_id")
        try:
            if "T" not in d["ts"]:
                raise ValueError
            times.append(datetime.fromisoformat(d["ts"]).replace(tzinfo=None))
        except ValueError:
            bad("ts")
        try:
            date.fromisoformat(d["dob"])
        except ValueError:
            bad("dob")
        if not d["name"].strip():
            bad("name")
        if not re.fullmatch(r"[1-9][0-9]{5}", d["pin_code"]):
            bad("pin_code")
        for c in ("device_id", "sim_hash", "payout_account_hash"):
            if not d[c].strip():
                bad(c)
        if not re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", d["ifsc"]):
            bad("ifsc")
        if not re.fullmatch(r"[0-9]+", d["amount"]) or not 1000 <= int(d["amount"]) <= 50000:
            bad("amount")
        if d["channel"] not in ("android", "ios", "web"):
            bad("channel")
    if len(set(ids)) != len(ids):
        errors.append("applications.csv: duplicate application ids")
    if times and max(times) - min(times) > timedelta(days=90):
        errors.append("applications.csv: rows span more than 90 days")
    return errors, ids


def check_labels(path, ids):
    header, rows = read(path)
    if header != ["application_id", "ring_id"]:
        return ["labels.csv: header must be application_id,ring_id"], {}
    errors, known, labels = [], set(ids), {}
    for n, r in enumerate(rows, 2):
        if len(r) != 2 or not r[1].strip():
            errors.append("labels.csv line %d: malformed" % n)
        elif r[0] in labels:
            errors.append("labels.csv line %d: %s labelled twice" % (n, r[0]))
        else:
            labels[r[0]] = r[1]
            if r[0] not in known:
                errors.append("labels.csv line %d: unknown id %s" % (n, r[0]))
    share = len(labels) / max(1, len(ids))
    if not 0.02 <= share <= 0.10:
        errors.append("labels.csv: ring members are %.2f%% of rows, need 2-10%%" % (100 * share))
    if len(set(labels.values())) < 3:
        errors.append("labels.csv: fewer than 3 rings")
    return errors, labels


def check_readme(path):
    text = Path(path).read_text(encoding="utf-8")
    errors = []
    families = [x for x in text.splitlines() if x.startswith("Attack family:")]
    if len(families) < 2:
        errors.append("testcases/README.md: fewer than 2 'Attack family:' lines")
    if len(text.split()) > 300:
        errors.append("testcases/README.md: %d words, limit 300" % len(text.split()))
    return errors


def check_scores(path, ids):
    header, rows = read(path)
    if header != ["application_id", "fraud_score", "ring_id"]:
        return ["scores.csv: header must be application_id,fraud_score,ring_id"]
    errors = []
    if [r[0] if r else "" for r in rows] != list(ids):
        errors.append("scores.csv: ids must match the input, once each and in the same order")
    for n, r in enumerate(rows, 2):
        try:
            ok = len(r) == 3 and 0 <= float(r[1]) <= 1 and (not r[2] or ID.fullmatch(r[2]))
        except ValueError:
            ok = False
        if not ok:
            errors.append("scores.csv line %d: malformed" % n)
    return errors


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--scores")
    ap.add_argument("--format-only", action="store_true",
                    help="skip the row-count and ring-share rules (for the 200-row sample)")
    a = ap.parse_args()
    d = Path(a.dir)
    errors, ids = check_applications(d / "applications.csv", None if a.format_only else 5000)
    e, labels = check_labels(d / "labels.csv", ids)
    errors += e + check_readme(d / "README.md")
    if a.scores:
        errors += check_scores(a.scores, ids)
    for e in errors[:50]:
        print("ERROR", e)
    print("%s: %d rows, %d ring members (%.2f%%), %d rings, %d errors" % (
        "FAILED" if errors else "PASSED", len(ids), len(labels),
        100 * len(labels) / max(1, len(ids)), len(set(labels.values())), len(errors)))
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
