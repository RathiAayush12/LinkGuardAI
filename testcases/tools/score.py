#!/usr/bin/env python3
"""Local scorer for PS-02, for development. The organisers' bfb_checker.py is the reference.

    python testcases/tools/score.py --scores scores.csv --labels testcases/labels.csv

score = 50 x recall at 2% FPR + 25 x ring precision + 25 x ring recall

Details of this version. The official checker differs in two ways, neither of which affects our entry:
it counts one-member clusters as predicted rings, and it does not force one-to-one matching.
* False positives are counted over applications that belong to no ring.
* The threshold is set on the scored file, as the specification says. It is the lowest score whose
  FPR stays at or below 2%. Tied scores are accepted or rejected together (the pessimistic choice).
  A threshold frozen on validation data can be reported as well with --threshold.
* Rings are matched one to one, at Jaccard >= 0.5, with a maximum matching.
* Blank ring ids and one-member clusters are not clusters. No clusters means precision 0.
"""
import argparse
import csv


def recall_at_fpr(scores, positives, max_fpr=0.02):
    """scores: {id: score}. Returns (recall, fpr, threshold)."""
    npos = sum(1 for a in scores if a in positives)
    nneg = len(scores) - npos
    groups = {}
    for a, s in scores.items():
        g = groups.setdefault(s, [0, 0])
        g[a in positives] += 1
    tp = fp = 0
    best = (0.0, 0.0, float("inf"))
    for s in sorted(groups, reverse=True):
        fp += groups[s][0]
        tp += groups[s][1]
        if nneg and fp / nneg > max_fpr:
            break
        best = (tp / npos if npos else 0.0, fp / nneg if nneg else 0.0, s)
    return best


def clusters(assignment, min_size=2):
    out = {}
    for a, g in assignment.items():
        if g:
            out.setdefault(g, set()).add(a)
    return {g: m for g, m in out.items() if len(m) >= min_size}


def match_rings(predicted, true, min_jaccard=0.5):
    """Maximum one-to-one matching; returns {predicted ring: true ring}."""
    where = {a: g for g, m in true.items() for a in m}
    edges = {}
    for p, m in predicted.items():
        overlap = {}
        for a in m:
            if a in where:
                overlap[where[a]] = overlap.get(where[a], 0) + 1
        edges[p] = [g for g, k in sorted(overlap.items())
                    if k / (len(m) + len(true[g]) - k) >= min_jaccard]
    owner = {}

    def assign(p, tried):
        for g in edges[p]:
            if g not in tried:
                tried.add(g)
                if g not in owner or assign(owner[g], tried):
                    owner[g] = p
                    return True
        return False

    for p in sorted(edges):
        assign(p, set())
    return {p: g for g, p in owner.items()}


def evaluate(scores, rings, labels, threshold=None):
    """scores {id: float}, rings {id: label or ''}, labels {id: ring} -> metrics."""
    recall, fpr, thr = recall_at_fpr(scores, labels)
    pred, true = clusters(rings), clusters(labels, 1)
    matched = match_rings(pred, true)
    rp = len(matched) / len(pred) if pred else 0.0
    rr = len(matched) / len(true) if true else 0.0
    out = {"score": 50 * recall + 25 * rp + 25 * rr, "recall_at_2pct_fpr": recall,
           "ring_precision": rp, "ring_recall": rr, "fpr": fpr, "threshold": thr,
           "predicted_rings": len(pred), "true_rings": len(true), "matched_rings": len(matched)}
    if threshold is not None:
        tp = sum(s >= threshold and a in labels for a, s in scores.items())
        fp = sum(s >= threshold and a not in labels for a, s in scores.items())
        out["frozen"] = {"threshold": threshold, "recall": tp / max(1, len(labels)),
                         "fpr": fp / max(1, len(scores) - len(labels)),
                         "precision": tp / max(1, tp + fp),
                         "f1": 2 * tp / max(1, tp + fp + len(labels))}
    return out


def load(scores_path, labels_path):
    with open(scores_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(labels_path, encoding="utf-8-sig", newline="") as f:
        labels = {r["application_id"]: r["ring_id"] for r in csv.DictReader(f)}
    return ({r["application_id"]: float(r["fraud_score"]) for r in rows},
            {r["application_id"]: r["ring_id"].strip() for r in rows}, labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--threshold", type=float, help="also report this frozen threshold")
    a = ap.parse_args()
    for k, v in evaluate(*load(a.scores, a.labels), threshold=a.threshold).items():
        print("%-20s %s" % (k, "%.4f" % v if isinstance(v, float) else v))


if __name__ == "__main__":
    main()
