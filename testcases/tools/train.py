#!/usr/bin/env python3
"""Train and select every model on synthetic development data, then freeze them in models/artifacts.

    python testcases/tools/train.py [--cache DIR]

Coordinated bursts are never generated here, and testcases/ data is never opened.
"""
import argparse
import json
from collections import Counter

import joblib
import numpy as np

from devdata import ROOT, SEEN, load
from linkguard import learners, rings
from linkguard.detector import hybrid_inputs
from linkguard.features import FEATURES
from score import evaluate, recall_at_fpr

APP_GRID = {
    "logistic": [(learners.Logistic, dict(C=c)) for c in (0.003, 0.03, 0.3)],
    "random_forest": [(learners.Forest, dict(depth=d, leaf=k)) for d, k in ((8, 10), (14, 4))],
    "xgboost": [(learners.Boosted, dict(depth=d, rounds=r)) for d in (3, 5) for r in (200, 500)],
}


def stack(ds):
    return np.vstack([d.X for d in ds]), np.concatenate([d.y for d in ds])


def mean_recall(ds, scores):
    return float(np.mean([recall_at_fpr(dict(zip(d.ids, np.round(s, 4))), d.labels)[0]
                          for d, s in zip(ds, scores)]))


def select_app_model(A, V, columns=None, grid=APP_GRID):
    """Best validation recall at 2% FPR over the grid; returns (model, name, parameters, table)."""
    cols = np.arange(len(FEATURES)) if columns is None else np.asarray(columns)
    X, y = stack(A)
    jobs = [(name, cls, kw) for name, options in grid.items() for cls, kw in options]

    def fit(name, cls, kw):
        m = cls().fit(X[:, cols], y, **kw)
        return mean_recall(V, [m.predict(d.X[:, cols]) for d in V]), m, name, kw

    done = joblib.Parallel(n_jobs=4)(joblib.delayed(fit)(*j) for j in jobs)
    table = [{"model": n, "params": kw, "val_recall": round(r, 4)}
             for r, _, n, kw in done]
    best = max(done, key=lambda x: x[0])
    return *best[1:], table


def fit_scores(B, V, pB, pV):
    """Calibrated probability against a learned hybrid with earlier linked applications."""
    y = np.concatenate([d.y for d in B])
    iB = [hybrid_inputs(p, d.history) for p, d in zip(pB, B)]
    iV = [hybrid_inputs(p, d.history) for p, d in zip(pV, V)]
    out = {}
    for kind, k in (("calibrated", 1), ("hybrid", 4)):
        m = learners.Logistic().fit(np.vstack(iB)[:, :k], y, C=1.0, balanced=False)
        out[kind] = (mean_recall(V, [m.predict(x[:, :k]) for x in iV]), m)
    kind = max(out, key=lambda k: out[k][0])
    return kind, out[kind][1], {k: round(v[0], 4) for k, v in out.items()}


def graph_of(d):
    return rings.full_graph(d.rows, d.table)


def cut_rows(d):
    """Every bridge cut of every component; label 1 when it separates different groups."""
    graph, trace = graph_of(d), []
    for c in rings.candidates(d.table, graph):
        rings.split(d.table, graph, c, None, 1.0, trace)
    X, y = [], []
    for sides, x in trace:
        top = [Counter(d.ring[i] for i in s).most_common(1)[0] for s in sides]
        pure = all(k >= 0.7 * len(s) for (_, k), s in zip(top, sides))
        X.append(x)
        y.append(int(pure and top[0][0] != top[1][0]))
    return np.array(X).reshape(-1, len(rings.CUT_FEATURES)), y


def fit_cuts(C):
    done = joblib.Parallel(n_jobs=6)(joblib.delayed(cut_rows)(d) for d in C)
    X, y = np.vstack([x for x, _ in done]), np.concatenate([y for _, y in done])
    return learners.Boosted().fit(X, y, depth=4, rounds=200), {"cuts": len(y),
                                                             "separating": int(y.sum())}


def structure(d, cut_model, modes):
    """{mode: (clusters, features without probabilities, label)}; Jaccard >= 0.5 is a hit."""
    graph, true, out, none = graph_of(d), {}, {}, np.zeros(len(d.rows))
    for i, g in enumerate(d.ring):
        if g:
            true.setdefault(g, set()).add(i)
    for mode, thr in modes:
        cl = rings.candidates(d.table, graph, mode, cut_model, thr)
        y = [max(len(set(c) & m) / len(set(c) | m) for m in true.values()) >= 0.5 for c in cl]
        out[mode, thr] = cl, rings.describe(d.table, graph, cl, none), np.array(y, dtype=int)
    return out


def with_probabilities(clusters, X, p):
    """Fill in the four probability features, so that structure is computed only once."""
    X = X.copy()
    for k, c in enumerate(clusters):
        q = p[c]
        X[k, -4:] = q.mean(), np.median(q), q.max(), q[len(c) // 2:].mean()
    return X


def ring_quality(ds, found, threshold):
    out = []
    for d, clusters in zip(ds, found):
        ids, _ = rings.assign(d.rows, clusters, threshold)
        e = evaluate(dict.fromkeys(d.ids, 0.0), dict(zip(d.ids, ids)), d.labels)
        out.append((e["ring_precision"], e["ring_recall"]))
    return np.mean(out, axis=0)


# 0.5 comes first among the cut thresholds so that a tie keeps the neutral value.
MODES = [("components", 1.0), ("louvain", 1.0)] + [("cuts", t) for t in (0.5, 0.3, 0.7, 0.9)]
RING_GRID = [("logistic", learners.Logistic, dict(C=0.1)),
             ("xgboost", learners.Boosted, dict(depth=3, rounds=150)),
             ("random_forest", learners.Forest, dict(depth=6, leaf=4))]


def structures(ds, cut_model, modes=MODES):
    return joblib.Parallel(n_jobs=6)(joblib.delayed(structure)(d, cut_model, modes) for d in ds)


def fit_rings(B, V, pB, pV, sB, sV, modes=MODES, grid=RING_GRID):
    table, best = [], None
    for mode in modes:
        tr = [(with_probabilities(s[mode][0], s[mode][1], p), s[mode][2]) for s, p in zip(sB, pB)]
        va = [with_probabilities(s[mode][0], s[mode][1], p) for s, p in zip(sV, pV)]
        for name, cls, kw in grid:
            m = cls().fit(np.vstack([x for x, _ in tr]), np.concatenate([y for _, y in tr]), **kw)
            found = [list(zip(m.predict(x).tolist(), s[mode][0])) for x, s in zip(va, sV)]
            thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
            q = [ring_quality(V, found, t) for t in thresholds]
            total = np.array([a.sum() for a in q])
            # Middle of the best plateau: less fragile than its first point.
            top = np.flatnonzero(total >= total.max() - 1e-9)
            k = top[len(top) // 2]
            table.append({"model": name, "mode": mode[0], "cut_threshold": mode[1],
                          "threshold": float(thresholds[k]), "plateau": len(top),
                          "ring_precision": round(q[k][0], 4), "ring_recall": round(q[k][1], 4)})
            key = (round(total[k], 6), len(top))
            if best is None or key > best[0]:
                best = (key, m, name, mode, float(thresholds[k]))
    return best[1:], table


def train(data, columns=None):
    """Full training pass. columns limits the application features, for ablations."""
    A, B, V = data["A"], data["B"], data["V"]
    cols = np.arange(len(FEATURES)) if columns is None else np.asarray(columns)
    app, app_name, app_params, app_table = select_app_model(A, V, cols)
    pB, pV = ([app.predict(d.X[:, cols]) for d in ds] for ds in (B, V))
    kind, score_model, score_table = fit_scores(B, V, pB, pV)
    cut_model, cut_table = fit_cuts(data["C"])
    (ring_model, ring_name, mode, ring_thr), ring_table = fit_rings(
        B, V, pB, pV, structures(B, cut_model), structures(V, cut_model))
    k = 1 if kind == "calibrated" else 4
    sV = [np.round(score_model.predict(hybrid_inputs(p, d.history)[:, :k]), 4)
          for p, d in zip(pV, V)]
    pooled = {(n, i): s for n, sc in enumerate(sV) for i, s in enumerate(sc)}
    pos = {(n, i) for n, d in enumerate(V) for i in np.flatnonzero(d.y)}
    _, _, flag = recall_at_fpr(pooled, pos)
    return {"app": app, "app_name": app_name, "app_params": app_params, "score": score_model, "score_kind": kind,
            "ring": ring_model, "ring_name": ring_name, "ring_mode": mode[0], "cut": cut_model,
            "cut_threshold": mode[1],
            "ring_threshold": ring_thr, "flag_threshold": float(flag),
            "selection": {"application": app_table, "score": score_table, "cuts": cut_table, "ring": ring_table}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache")
    a = ap.parse_args()
    m = train(load("ABVC", a.cache))
    out = ROOT / "models" / "artifacts"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*_model.*"):
        f.unlink()
    config = {"features": FEATURES, "cluster_features": rings.CLUSTER_FEATURES,
              "cut_features": rings.CUT_FEATURES,
              "app_model": learners.save(m["app"], out / "app_model"),
              "app_params": m["app_params"],
              "score_model": learners.save(m["score"], out / "score_model"),
              "ring_model": learners.save(m["ring"], out / "ring_model"),
              "score_kind": m["score_kind"], "cut_model": learners.save(m["cut"], out / "cut_model"),
              "ring_mode": m["ring_mode"], "cut_threshold": m["cut_threshold"],
              "ring_threshold": m["ring_threshold"], "flag_threshold": m["flag_threshold"],
              "training_families": list(SEEN), "selection": m["selection"]}
    (out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in config.items() if "features" not in k}, indent=1))


if __name__ == "__main__":
    main()
