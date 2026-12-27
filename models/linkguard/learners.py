"""Thin, serialisable wrappers around the classifiers."""
import json

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Logistic:
    """Standardised logistic regression, stored as JSON and evaluated with NumPy."""

    def __init__(self, mean=None, scale=None, coef=None, intercept=0.0):
        self.mean, self.scale, self.coef = (None if v is None else np.asarray(v, dtype=float)
                                            for v in (mean, scale, coef))
        self.intercept = float(intercept)

    def fit(self, X, y, C=0.1, balanced=True):
        from sklearn.linear_model import LogisticRegression
        X = np.asarray(X, dtype=float)
        self.mean, self.scale = X.mean(0), X.std(0)
        self.scale[self.scale < 1e-9] = 1.0
        m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced" if balanced else None)
        m.fit((X - self.mean) / self.scale, y)
        self.coef, self.intercept = m.coef_[0], float(m.intercept_[0])
        return self

    def predict(self, X):
        z = np.clip((np.asarray(X, dtype=float) - self.mean) / self.scale, -8, 8)
        return sigmoid(z @ self.coef + self.intercept)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "coef": self.coef.tolist(), "intercept": self.intercept}


class Forest:
    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y, depth=10, leaf=5):
        from sklearn.ensemble import RandomForestClassifier
        self.model = RandomForestClassifier(300, max_depth=depth, min_samples_leaf=leaf, n_jobs=2,
                                            class_weight="balanced_subsample", random_state=0)
        self.model.fit(X, y)
        self.model.n_jobs = 1
        return self

    def predict(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]


class Boosted:
    def __init__(self, booster=None):
        self.booster = booster

    def fit(self, X, y, depth=4, rounds=300, eta=0.05, columns=0.5):
        import xgboost as xgb
        y = np.asarray(y)
        # Square-root weighting: full inverse weighting distorts the ranking near the top.
        weight = float(np.sqrt((y == 0).sum() / max(1, (y == 1).sum())))
        self.booster = xgb.train(
            {"objective": "binary:logistic", "max_depth": depth, "eta": eta, "subsample": 0.8,
             "colsample_bytree": columns, "min_child_weight": 3, "lambda": 2.0, "seed": 0,
             "scale_pos_weight": weight, "tree_method": "hist", "nthread": 2},
            xgb.DMatrix(np.asarray(X, dtype=np.float32), label=y), rounds)
        return self

    def predict(self, X):
        import xgboost as xgb
        return self.booster.predict(xgb.DMatrix(np.asarray(X, dtype=np.float32))).astype(float)


def save(model, stem):
    """Write a model next to stem and return its description for the configuration file."""
    if isinstance(model, Logistic):
        stem.with_suffix(".json").write_text(json.dumps(model.to_dict()), encoding="utf-8")
        return {"kind": "logistic", "file": stem.name + ".json"}
    if isinstance(model, Boosted):
        model.booster.save_model(str(stem.with_suffix(".ubj")))
        return {"kind": "xgboost", "file": stem.name + ".ubj"}
    import joblib
    joblib.dump(model.model, stem.with_suffix(".joblib"), compress=3)
    return {"kind": "random_forest", "file": stem.name + ".joblib"}


def load(spec, folder):
    path = folder / spec["file"]
    if spec["kind"] == "logistic":
        return Logistic(**json.loads(path.read_text(encoding="utf-8")))
    if spec["kind"] == "xgboost":
        import xgboost as xgb
        b = xgb.Booster({"nthread": 1})
        b.load_model(str(path))
        return Boosted(b)
    import joblib
    return Forest(joblib.load(path))
