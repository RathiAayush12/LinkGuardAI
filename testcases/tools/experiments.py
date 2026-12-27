#!/usr/bin/env python3
"""Evaluate the frozen models: system comparison, ablations, held-out family, final test set.

    python testcases/tools/experiments.py [--cache DIR]      # after train.py

Nothing measured here feeds back into training. Writes models/artifacts/experiments.json.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import psutil
from sklearn.metrics import average_precision_score

import score
from devdata import ROOT, load
from linkguard import learners, rings
from linkguard.baseline import baseline_scores
from linkguard.detector import Detector
from linkguard.features import FEATURES, GROUPS
from train import RING_GRID, fit_rings, stack, structures, with_probabilities

OUT = ROOT / "models" / "artifacts" / "experiments.json"
METRICS = ["score", "recall_at_2pct_fpr", "ring_precision", "ring_recall", "pr_auc", "precision",
           "recall", "f1", "fpr"]


def measure(d, s, ring_ids, flag):
    """Official metrics, PR-AUC and the frozen operating point for one dataset."""
    s = np.round(s, 4)
    e = score.evaluate(dict(zip(d.ids, s)), dict(zip(d.ids, ring_ids)), d.labels, flag)
    f = e.pop("frozen")
    return {**e, "pr_auc": float(average_precision_score(d.y, s)), **{
        k: f[k] for k in ("precision", "recall", "f1", "fpr")}}


def average(ms):
    out = {k: round(float(np.mean([m[k] for m in ms])), 4) for k in METRICS}
    out["score_sd"] = round(float(np.std([m["score"] for m in ms])), 2)
    return out


def rule_scores(d):
    """Exact matching only: how many other people used my identifiers before me."""
    s = np.zeros(len(d.rows))
    last = {}
    for i in d.table.order:
        people = set()
        for c in ("device_id", "sim_hash", "payout_account_hash"):
            seen = last.setdefault((c, d.rows[i][c]), set())
            people |= seen
            seen.add(d.table.person[i])
        s[i] = min(1.0, len(people - {d.table.person[i]}) / 10)
    graph = rings.full_graph(d.rows, d.table)
    cl = [(1.0, c) for c in graph.components()
          if len(c) >= 3 and len({d.table.person[i] for i in c}) >= 3]
    return s, rings.assign(d.rows, cl, 0.5)[0]


def pipeline(data, S, cols, params, mode):
    """Retrain the chosen model types on a feature subset; measure on T."""
    X, y = stack(data["A"])
    app = learners.Boosted().fit(X[:, cols], y, **params)
    p = {s: [app.predict(d.X[:, cols]) for d in data[s]] for s in "BVT"}
    cal = learners.Logistic().fit(
        np.concatenate([learners.logit(x) for x in p["B"]])[:, None],
        np.concatenate([d.y for d in data["B"]]), C=1.0, balanced=False)
    final = {s: [cal.predict(learners.logit(x)[:, None]) for x in p[s]] for s in "VT"}
    pooled = {(n, i): v for n, x in enumerate(final["V"]) for i, v in enumerate(np.round(x, 4))}
    flag = score.recall_at_fpr(pooled, {(n, i) for n, d in enumerate(data["V"])
                                        for i in np.flatnonzero(d.y)})[2]
    (ring, _, _, thr), _ = fit_rings(data["B"], data["V"], p["B"], p["V"], S["B"], S["V"],
                                     [mode], RING_GRID[:1])
    out = []
    for d, q, x, s in zip(data["T"], p["T"], final["T"], S["T"]):
        cl, base, _ = s[mode]
        risk = ring.predict(with_probabilities(cl, base, q)).tolist()
        out.append(measure(d, x, rings.assign(d.rows, list(zip(risk, cl)), thr)[0], flag))
    return average(out)


def frozen(det, d):
    """Run the shipped detector on one dataset, reusing its extracted features."""
    p, s = det.score(d.X, d.history)
    ids, risk, _ = det.rings(d.rows, d.table, p)
    return s, ids, risk


def breakdown(ds, results):
    """What was caught and missed, by family and cause, at each file's 2% FPR threshold."""
    fam, causes, false, ring_hits = {}, Counter(), Counter(), {}
    for d, (s, ids, _) in zip(ds, results):
        s = np.round(s, 4)
        thr = score.recall_at_fpr(dict(zip(d.ids, s)), d.labels)[2]
        where = score.match_rings(score.clusters(dict(zip(d.ids, ids))), score.clusters(d.labels, 1))
        for g in set(d.labels.values()):
            f = d.family[d.ring.index(g)]
            ring_hits.setdefault(f, []).append(g in where.values())
        for i in range(len(d.ids)):
            hit = s[i] >= thr
            if d.y[i]:
                fam.setdefault(d.family[i], []).append(hit)
                if not hit:
                    causes["no earlier linked application" if not d.history[i]
                           else "linked but scored low"] += 1
            elif hit:
                false[d.kind[i]] += 1
    n = sum(len(v) for v in fam.values())
    first = sum(1 for d in ds for i in np.flatnonzero(d.y) if not d.history[i])
    return {"application_recall_by_family": {f: round(float(np.mean(v)), 4) for f, v in sorted(fam.items())},
            "ring_recall_by_family": {f: round(float(np.mean(v)), 4) for f, v in sorted(ring_hits.items())},
            "rings": {f: len(v) for f, v in sorted(ring_hits.items())}, "ring_members": n,
            "missed_by_cause": dict(causes), "false_positives_by_kind": dict(false.most_common()),
            "members_without_earlier_link": round(first / n, 4)}


def official_run(path):
    """Wall time and peak memory of the real command on a real file."""
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "scores.csv"
        start, peak = time.time(), [0]
        proc = subprocess.Popen([sys.executable, str(ROOT / "run.py"), "--input", str(path),
                                 "--output", str(out)])

        def watch():
            while proc.poll() is None:
                try:
                    me = psutil.Process(proc.pid)
                    rss = sum(x.memory_info().rss for x in [me, *me.children(recursive=True)])
                    peak[0] = max(peak[0], rss)
                except psutil.Error:
                    pass
                time.sleep(0.05)
        w = threading.Thread(target=watch)
        w.start()
        proc.wait()
        seconds = time.time() - start
        w.join()
        if proc.returncode:
            raise RuntimeError("run.py failed")
        s, g, labels = score.load(out, ROOT / "testcases" / "labels.csv")
    return s, g, labels, {"seconds": round(seconds, 1), "peak_mb": round(peak[0] / 1e6)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache")
    a = ap.parse_args()
    det, res = Detector(), {}
    flag = det.config["flag_threshold"]

    # The final test set, through the official command, before the machine is busy.
    cases = ROOT / "testcases"
    s, g, labels, cost = official_run(cases / "applications.csv")
    final = score.evaluate(s, g, labels, flag)
    y = np.array([i in labels for i in s])
    final["pr_auc"] = round(float(average_precision_score(y, list(s.values()))), 4)
    res["final_test_set"] = {**final, **cost}

    data = load("ABVTH", a.cache)
    mode = (det.config["ring_mode"], det.config["cut_threshold"])
    plain = ("components", 1.0)
    S = {k: structures(data[k], det.cut_model, [plain, mode]) for k in "BVT"}

    ran = {k: [frozen(det, d) for d in data[k]] for k in "TH"}
    for k, name in (("T", "fresh_test"), ("H", "held_out_bursts")):
        ms = [measure(d, r[0], r[1], flag) for d, r in zip(data[k], ran[k])]
        res[name] = {**average(ms), "datasets": len(ms), "per_dataset_score": [
            round(m["score"], 2) for m in ms], **breakdown(data[k], ran[k]),
            "predicted_rings": sum(m["predicted_rings"] for m in ms),
            "matched_rings": sum(m["matched_rings"] for m in ms),
            "true_rings": sum(m["true_rings"] for m in ms)}

    # What point-in-time scoring costs: let the ring stage, which sees the future, raise scores.
    ms = [measure(d, np.maximum(r[0], [r[2].get(x, 0.0) for x in r[1]]), r[1], flag)
          for d, r in zip(data["T"], ran["T"])]
    res["if_scores_could_see_the_future"] = average(ms)

    every = list(range(len(FEATURES)))
    index = {f: i for i, f in enumerate(FEATURES)}

    def cols(*groups):
        return sorted(index[f] for g in groups for f in GROUPS[g])

    def without(test):
        return [i for i, f in enumerate(FEATURES) if not test(f)]

    chosen = det.config["app_params"]      # XGBoost settings of the shipped model
    systems = {
        "1 baseline (starter kit)": None, "2 exact entity matching": None,
        "3 entity-aware ML": (cols("application", "entity"), plain),
        "4 + temporal features": (cols("application", "entity", "temporal"), plain),
        "5 + relation and graph features": (every, plain),
        "6 full system (+ learned cuts)": (every, mode)}
    ablations = {
        "no device features": without(lambda f: f.startswith("device") or f.endswith("n_device")
                                      or f.startswith("new_")),
        "no SIM features": without(lambda f: f.startswith("sim") or f.endswith("n_sim")
                                   or f == "new_sim_old_device"),
        "no payout-account features": without(lambda f: f.startswith("account")
                                              or f.endswith("n_account")
                                              or f == "new_device_old_account"),
        "no temporal features": without(lambda f: f in GROUPS["temporal"]),
        "no graph centrality": without(lambda f: f in GROUPS["centrality"]),
        "no community features": without(lambda f: f in GROUPS["community"]),
        "no relation-aware aggregation": without(lambda f: f in GROUPS["relation"]),
        "no component structure": without(lambda f: f in GROUPS["structure"])}
    jobs = {k: v for k, v in systems.items() if v}
    jobs.update({k: (c, mode) for k, c in ablations.items()})
    done = dict(zip(jobs, joblib.Parallel(n_jobs=4)(
        joblib.delayed(pipeline)(data, S, c, chosen, m) for c, m in jobs.values())))
    res["systems"], res["ablations"] = {}, {}
    for k in systems:
        if k in done:
            res["systems"][k] = done[k]
        else:
            f = (lambda d: baseline_scores(d.rows)) if k[0] == "1" else rule_scores
            res["systems"][k] = average([measure(d, *f(d), 0.2) for d in data["T"]])
    res["ablations"] = {k: done[k] for k in ablations}
    gain = det.app_model.booster.get_score(importance_type="total_gain")
    total = sum(gain.values())
    res["feature_gain"] = {FEATURES[int(k[1:])]: round(v / total, 4) for k, v in sorted(
        gain.items(), key=lambda x: -x[1])[:20]}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
