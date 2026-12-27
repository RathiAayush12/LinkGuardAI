"""Input parsing, schema validation and output writing. Nothing here reads ground truth."""
import csv
import math
from datetime import datetime, timezone

COLUMNS = ["application_id", "ts", "name", "dob", "pin_code", "device_id", "sim_hash",
           "payout_account_hash", "ifsc", "amount", "channel"]


class SchemaError(ValueError):
    """The input file cannot be interpreted as an applications file."""


def parse_ts(text):
    """ISO date-time -> epoch seconds (naive times are read as UTC); None if unreadable."""
    try:
        t = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.timestamp()


def read_applications(path):
    """Read rows as dicts of stripped strings, in file order."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = [(h or "").strip() for h in (reader.fieldnames or [])]
        missing = [c for c in COLUMNS if c not in header]
        if missing:
            raise SchemaError("input is missing columns: " + ", ".join(missing))
        reader.fieldnames = header
        rows = [{c: (r.get(c) or "").strip() for c in COLUMNS} for r in reader]
    seen = set()
    for n, r in enumerate(rows, 2):
        if not r["application_id"]:
            raise SchemaError("line %d: empty application_id" % n)
        if r["application_id"] in seen:
            raise SchemaError("line %d: duplicate application_id %s" % (n, r["application_id"]))
        seen.add(r["application_id"])
    return rows


def write_scores(path, rows, scores, ring_ids):
    """One line per application, in input order."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["application_id", "fraud_score", "ring_id"])
        for r, s, g in zip(rows, scores, ring_ids, strict=True):
            s = float(s)
            s = min(1.0, max(0.0, s)) if math.isfinite(s) else 0.0
            w.writerow([r["application_id"], "%.4f" % s, g])
