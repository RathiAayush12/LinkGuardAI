#!/usr/bin/env python3
"""Local test suite.  python testcases/tools/tests.py [TestClass ...]"""
import csv
import hashlib
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
from devdata import ROOT  # noqa: E402  (also sets the import path)
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import score  # noqa: E402
import validate  # noqa: E402
from generator import COLUMNS, Config, generate  # noqa: E402
from linkguard.baseline import baseline_scores  # noqa: E402
from linkguard.data_io import read_applications  # noqa: E402
from linkguard.detector import Detector  # noqa: E402
from linkguard.entities import Entities, canonical, name_similarity  # noqa: E402
from linkguard.features import Table, extract  # noqa: E402
from linkguard.graph import TemporalGraph, louvain  # noqa: E402

CASES = ROOT / "testcases"
KIT = ROOT.parent / "ps02-one-person-many-phones"
KIT_SHA = "e3fcedc176f2dc0974b962195ca42714550a4154fe16b6bca2d252c8d4250345"


def app(k, device, sim, account, ts="2026-09-01T10:00:00", name="Asha Rao", dob="1990-01-01"):
    return dict(zip(COLUMNS, ["A%03d" % k, ts, name, dob, "781001", device, sim, account,
                              "SBIN0001234", "5000", "android"]))


def write(path, rows, header=COLUMNS):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, header, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def cli(source, target):
    return subprocess.run([sys.executable, str(ROOT / "run.py"), "--input", str(source),
                           "--output", str(target)], capture_output=True, text=True)


class Scorer(unittest.TestCase):
    def test_recall_threshold(self):
        # 100 negatives allow two false positives.
        s = {"n%d" % i: i / 1000 for i in range(100)}
        s.update(p1=0.9, p2=0.0975, p3=0.0965)
        r, fpr, thr = score.recall_at_fpr(s, {"p1", "p2", "p3"})
        self.assertAlmostEqual(r, 2 / 3)
        self.assertAlmostEqual(fpr, 0.02)
        self.assertAlmostEqual(thr, 0.0975)

    def test_ties_are_pessimistic(self):
        s = {"n%d" % i: 0.5 for i in range(100)}
        s["p"] = 0.5
        self.assertEqual(score.recall_at_fpr(s, {"p"})[0], 0.0)

    def test_matching(self):
        true = {"R1": set("abcd"), "R2": set("wxyz")}
        self.assertEqual(score.match_rings({"G1": set("ab")}, true), {"G1": "R1"})     # exactly 0.5
        self.assertEqual(score.match_rings({"G1": set("abwx")}, true), {})
        self.assertEqual(len(score.match_rings({"G1": set("ab"), "G2": set("cd")}, true)), 1)

    def test_singletons_and_blanks(self):
        ids = list("abcdef")
        e = score.evaluate(dict.fromkeys(ids, 0.0), dict(zip(ids, ["G1", "G1", "G2", "", "", ""])),
                           {"a": "R1", "b": "R1"})
        self.assertEqual((e["ring_precision"], e["ring_recall"]), (1.0, 1.0))
        self.assertEqual(score.evaluate(dict.fromkeys(ids, 0.0), dict.fromkeys(ids, ""),
                                        {"a": "R1"})["score"], 0.0)

    def test_perfect(self):
        ids, lab = ["p1", "p2", "p3"] + ["n%d" % i for i in range(50)], dict.fromkeys(
            ["p1", "p2", "p3"], "R")
        e = score.evaluate({a: float(a in lab) for a in ids}, {a: lab.get(a, "") for a in ids}, lab)
        self.assertEqual(e["score"], 100.0)

    def test_baseline_on_sample(self):
        rows = read_applications(KIT / "sample" / "applications.csv")
        s, g = baseline_scores(rows)
        ids = [r["application_id"] for r in rows]
        with open(KIT / "sample" / "labels.csv", newline="") as f:
            lab = {r["application_id"]: r["ring_id"] for r in csv.DictReader(f)}
        self.assertEqual(score.evaluate(dict(zip(ids, s)), dict(zip(ids, g)), lab)["score"], 100.0)


class Validator(unittest.TestCase):
    def test_submitted_set(self):
        errors, ids = validate.check_applications(CASES / "applications.csv")
        more, labels = validate.check_labels(CASES / "labels.csv", ids)
        self.assertEqual(errors + more + validate.check_readme(CASES / "README.md"), [])
        self.assertTrue(100 <= len(labels) <= 500)

    def test_rejects_bad_rows(self):
        good = app(1, "d", "s", "a")
        for field, value in (("ts", "yesterday"), ("pin_code", "012345"), ("ifsc", "SBIN1001234"),
                             ("amount", "999"), ("channel", "sms"), ("dob", "1990-13-01"),
                             ("device_id", ""), ("application_id", "A 1")):
            with tempfile.TemporaryDirectory() as d:
                write(Path(d) / "a.csv", [good, dict(good, application_id="A2") | {field: value}])
                self.assertTrue(validate.check_applications(Path(d) / "a.csv", None)[0], field)
                write(Path(d) / "a.csv", [good, good])
                self.assertTrue(validate.check_applications(Path(d) / "a.csv", None)[0])

    def test_generator_is_reproducible(self):
        df = generate(Config())
        with open(CASES / "applications.csv", encoding="utf-8", newline="") as f:
            self.assertEqual(df[COLUMNS].astype(str).values.tolist(), list(csv.reader(f))[1:])


class Graph(unittest.TestCase):
    chain = [app(1, "d1", "s1", "a1"), app(2, "D1 ", "s2", "a2"), app(3, "d3", "s2", "a3"),
             app(4, "d4", "s4", "a3"), app(5, "d5", "s5", "a5")]

    def test_entity_resolution(self):
        e = Entities(self.chain)
        self.assertEqual(e.members["device"]["d1"], [0, 1])
        self.assertIsNone(canonical("Unknown"))
        self.assertIsNone(canonical("0000000000"))
        self.assertGreater(name_similarity("ramesh kalita", "rmesh kalita"), 0.9)

    def test_nodes_edges_components_and_hops(self):
        g = TemporalGraph.full(self.chain, Table(self.chain).ts)
        self.assertEqual({d["kind"] for _, d in g.g.nodes(data=True)},
                         {"application", "device", "sim", "account"})
        for u, v, d in g.g.edges(data=True):
            self.assertEqual(d["relation"], g.g.nodes[max(u, v)]["kind"])
            self.assertIn("ts", d)
        self.assertEqual(g.components(), [[0, 1, 2, 3], [4]])
        self.assertEqual(g.neighbourhood(0), {0: 0, 1: 1, 2: 2, 3: 3})   # A001 reaches A004

    def test_louvain(self):
        h = nx.Graph()
        for base in (0, 4):       # two groups, each sharing two entities, joined by one link
            for a in range(4):
                h.add_edge(base + a, 100 + base, weight=8)
                h.add_edge(base + a, 101 + base, weight=10)
        h.add_edge(0, 110, weight=9)
        h.add_edge(4, 110, weight=9)
        self.assertEqual(louvain(h, 8), [[0, 1, 2, 3], [4, 5, 6, 7]])
        for seed in range(300):                # must always end
            r = random.Random(seed)
            h, n = nx.Graph(), r.randint(5, 50)
            m = r.randint(2, n)
            for a in range(n):
                for k in range(3):
                    h.add_edge(a, n + k * m + r.randrange(m), weight=8 + k)
            self.assertEqual(sorted(x for p in louvain(h, n) for x in p), list(range(n)))


class Leakage(unittest.TestCase):
    def test_past_scores_ignore_the_future(self):
        rows = read_applications(CASES / "applications.csv")
        rows.sort(key=lambda r: r["ts"])
        det, cut = Detector(), 2500
        early = rows[:cut]
        while rows[cut]["ts"] == early[-1]["ts"]:
            cut += 1
            early = rows[:cut]
        # The full file adds 2,500 later rows, and one more that copies an early applicant.
        late = dict(early[7], application_id="ZZZ", ts="2026-12-30T00:00:00", name="Someone Else")
        everything = [late] + rows
        Xa, ha = extract(early)
        Xb, hb = extract(everything)
        np.testing.assert_array_equal(Xa, Xb[1:cut + 1])
        np.testing.assert_array_equal(det.score(Xa, ha)[1], det.score(Xb, hb)[1][1:cut + 1])


class Inference(unittest.TestCase):
    def test_official_command_and_determinism(self):
        with tempfile.TemporaryDirectory() as d:
            for k in (1, 2):
                p = cli(CASES / "applications.csv", Path(d) / ("%d.csv" % k))
                self.assertEqual((p.returncode, p.stdout, p.stderr), (0, "", ""))
            self.assertEqual((Path(d) / "1.csv").read_bytes(), (Path(d) / "2.csv").read_bytes())
            _, ids = validate.check_applications(CASES / "applications.csv")
            self.assertEqual(validate.check_scores(Path(d) / "1.csv", ids), [])


class Robustness(unittest.TestCase):
    def test_no_labels_no_network(self):
        """Run the CLI with an audit hook that records every file and socket it opens."""
        code = ("import sys, runpy\nseen = []\n"
                "sys.addaudithook(lambda e, a: seen.append(str(a[0])) if e == 'open' else "
                "seen.append(e) if e in ('socket.connect', 'socket.getaddrinfo') else None)\n"
                "sys.argv = ['run.py', '--input', sys.argv[1], '--output', sys.argv[2]]\n"
                "runpy.run_path(%r, run_name='__main__')\n"
                "bad = [x for x in seen if 'labels' in x.lower() or x.startswith('socket.')]\n"
                "sys.exit(repr(bad) if bad or not seen else 0)\n" % str(ROOT / "run.py"))
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, "-c", code, str(KIT / "sample" / "applications.csv"),
                                str(Path(d) / "s.csv")], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
        for f in [ROOT / "run.py", *(ROOT / "models").rglob("*.py")]:
            self.assertNotIn("labels.csv", f.read_text(encoding="utf-8"), f)

    def test_awkward_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            odd = [app(1, "d1", "s1", "a1", ts="2026-09-01T10:00:00Z"),
                   app(2, "d1", "s2", "a2", ts="broken", name="", dob="?"),
                   app(3, "unknown", "s3", "a3", ts="2026-09-01T10:00:00+05:30", name="आशा राव")]
            odd[2]["amount"] = "nan"
            for name, rows in (("odd", odd), ("one", odd[:1]), ("empty", []),
                               ("ring", [app(k, "d", "s%d" % k, "a%d" % k) for k in range(400)])):
                write(d / "in.csv", rows, COLUMNS[::-1])
                p = cli(d / "in.csv", d / "out.csv")
                self.assertEqual(p.returncode, 0, name + p.stderr)
                self.assertEqual(validate.check_scores(
                    d / "out.csv", [r["application_id"] for r in rows]), [], name)
            write(d / "in.csv", odd, COLUMNS[:-1])
            self.assertIn("missing columns: channel", cli(d / "in.csv", d / "out.csv").stderr)

    def test_sample(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(cli(KIT / "sample" / "applications.csv", Path(d) / "s.csv").returncode, 0)
            e = score.evaluate(*score.load(Path(d) / "s.csv", KIT / "sample" / "labels.csv"))
            self.assertEqual(e["ring_recall"], 1.0)
            self.assertEqual(e["ring_precision"], 1.0)


class Package(unittest.TestCase):
    def test_root(self):
        self.assertEqual(sorted(p.name for p in ROOT.iterdir() if p.name != ".git"), sorted(
            ["README.md", "requirements.txt", "run.py", "models", "testcases", "report"]))
        size = sum(p.stat().st_size for p in (ROOT / "models").rglob("*") if p.is_file())
        self.assertLess(size, 500e6)

    def test_documents(self):
        self.assertLessEqual(len((ROOT / "report/summary.md").read_text("utf-8").split()), 150)
        for f in ("memo.pdf", "deck.pdf"):
            self.assertEqual((ROOT / "report" / f).read_bytes()[:5], b"%PDF-")
        self.assertLess((ROOT / "report/deck.pdf").stat().st_size, 10e6)

    def test_starter_kit_untouched(self):
        self.assertEqual(kit_sha(), KIT_SHA)


def kit_sha():
    h = hashlib.sha256()
    for p in sorted(x for x in KIT.rglob("*") if x.is_file()):
        h.update(p.relative_to(KIT).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    unittest.main()
