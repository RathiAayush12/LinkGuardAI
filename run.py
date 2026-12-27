#!/usr/bin/env python3
"""PS-02 One Person, Many Phones: LinkGuard AI 2.0.

    python run.py --input applications.csv --output scores.csv

Optional analyst view (separate from scoring):

    python run.py --dashboard [--input applications.csv]
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "models"))
sys.dont_write_bytecode = True


def main():
    ap = argparse.ArgumentParser(description="Score loan applications and group fraud rings.")
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--dashboard", action="store_true", help="open the analyst ring view instead")
    a = ap.parse_args()
    if a.dashboard:
        import subprocess
        source = Path(a.input or ROOT / "testcases" / "applications.csv").resolve()
        app = ROOT / "models" / "linkguard" / "dashboard.py"
        sys.exit(subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(app), "--browser.gatherUsageStats",
             "false", "--theme.base", "light", "--", str(source)], env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}))
    if not a.input or not a.output:
        ap.error("--input and --output are required")

    from linkguard.data_io import SchemaError, read_applications, write_scores
    from linkguard.detector import Detector
    try:
        rows = read_applications(a.input)
    except (OSError, UnicodeDecodeError, SchemaError) as e:
        sys.exit("error: %s" % e)
    result = Detector().run(rows)
    write_scores(a.output, rows, result["scores"], result["ring_ids"])


if __name__ == "__main__":
    main()
