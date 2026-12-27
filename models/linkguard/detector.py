"""Inference: point-in-time fraud scores, then retrospective ring ids."""
import json
from pathlib import Path

import numpy as np

from . import learners, rings
from .features import FEATURES, Table, extract

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def hybrid_inputs(p, history):
    """Own probability plus the probabilities of earlier linked applications (never later ones)."""
    z = learners.logit(p)
    out = np.zeros((len(p), 4))
    for i, h in enumerate(history):
        if h:
            past = z[h]
            out[i] = z[i], past.mean(), past.max(), np.log1p(len(h))
        else:
            out[i] = z[i], z[i], z[i], 0.0
    return out


class Detector:
    def __init__(self, folder=ARTIFACTS):
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if self.config["features"] != FEATURES or \
                self.config["cluster_features"] != rings.CLUSTER_FEATURES or \
                self.config["cut_features"] != rings.CUT_FEATURES:
            raise RuntimeError("model artifacts do not match this code; rerun train.py")
        self.app_model = learners.load(self.config["app_model"], folder)
        self.score_model = learners.load(self.config["score_model"], folder)
        self.ring_model = learners.load(self.config["ring_model"], folder)
        self.cut_model = learners.load(self.config["cut_model"], folder)

    def score(self, X, history):
        """(application-model probability, final fraud score)."""
        p = self.app_model.predict(X)
        inputs = hybrid_inputs(p, history)
        if self.config["score_kind"] == "calibrated":
            inputs = inputs[:, :1]
        return p, self.score_model.predict(inputs)

    def rings(self, rows, t, p):
        graph = rings.full_graph(rows, t)
        clusters = rings.candidates(t, graph, self.config["ring_mode"], self.cut_model,
                                    self.config["cut_threshold"])
        X = rings.describe(t, graph, clusters, p)
        risk = self.ring_model.predict(X) if clusters else []
        found = [(float(r), c) for r, c in zip(risk, clusters)]
        return rings.assign(rows, found, self.config["ring_threshold"]) + (graph,)

    def run(self, rows):
        """Everything the CLI and the dashboard need."""
        if not rows:
            return {"scores": np.zeros(0), "ring_ids": [], "ring_risk": {}}
        t = Table(rows)
        X, history = extract(rows, t)
        p, s = self.score(X, history)
        ring_ids, risk, graph = self.rings(rows, t, p)
        return {"scores": s, "ring_ids": ring_ids, "ring_risk": risk, "table": t, "X": X, "p": p,
                "history": history, "graph": graph}
