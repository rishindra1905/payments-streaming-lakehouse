"""The fraud model: logistic regression trained on randomly undersampled data, with the decision
threshold chosen by expected cost.

This is the approach that came out cost-optimal in my master's capstone (cost-sensitive credit card
fraud detection): under high missed-fraud cost, undersampling plus logistic regression gave the
lowest expected cost. The capstone trained on a public card dataset whose features do not exist in
a payment stream, so here the same method is retrained on this project's synthetic data and its
streaming features.

The trained model is saved as plain JSON (scaler, coefficients, threshold) and turned into one SQL
expression, so Spark and DuckDB score natively: no pickles, no Python UDFs, no model server.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from lakehouse.sql import MODEL_FEATURES


@dataclass
class FraudModel:
    model_version: str
    features: list[str]
    means: list[float]
    scales: list[float]
    coefficients: list[float]
    intercept: float
    threshold: float
    cost_ratio: float
    metrics: dict

    def score_expression(self) -> str:
        """sigmoid(intercept + sum(coef * (x - mean) / scale)) as SQL.

        Numbers are written in exponent form (1.5e-01) because both engines read that as DOUBLE,
        while a plain 0.15 is a DECIMAL literal in Spark and DuckDB.
        """
        terms = [f"({self.intercept:.17e})"]
        for name, mean, scale, coef in zip(self.features, self.means, self.scales, self.coefficients, strict=True):
            terms.append(f"({coef:.17e}) * (({name} - ({mean:.17e})) / {scale:.17e})")
        return "1.0 / (1.0 + EXP(-(" + " + ".join(terms) + ")))"

    def score_rows(self, rows: list[dict]) -> list[float]:
        """The same score in plain Python, for tests."""
        out = []
        for row in rows:
            z = self.intercept + sum(
                c * (row[f] - m) / s for f, m, s, c in zip(self.features, self.means, self.scales, self.coefficients, strict=True)
            )
            out.append(1.0 / (1.0 + math.exp(-z)))
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> FraudModel:
        if not path.exists():
            raise SystemExit(f"No model at {path}. Train one first: python -m lakehouse train")
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def expected_cost(y_true, flagged, cost_ratio: float) -> float:
    """Cost per 1,000 payments: each missed fraud costs cost_ratio, each false alarm costs 1."""
    fn = sum(1 for y, f in zip(y_true, flagged, strict=True) if y == 1 and not f)
    fp = sum(1 for y, f in zip(y_true, flagged, strict=True) if y == 0 and f)
    return 1000 * (fn * cost_ratio + fp) / max(len(y_true), 1)


def train(
    frame,
    cost_ratio: float = 10.0,
    model_version: str = "lr_undersampled_v1",
    seed: int = 7,
) -> FraudModel:
    """Train on a pandas frame with MODEL_FEATURES, `label` (fraud chargeback) and `event_epoch`.

    Split by time, never randomly, because the model will score the future:
    first 70% of the timeline to train, next 15% to pick the threshold, last 15% to report.
    """
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    frame = frame.sort_values("event_epoch").reset_index(drop=True)
    n = len(frame)
    train_df, valid_df, test_df = (
        frame.iloc[: int(n * 0.70)],
        frame.iloc[int(n * 0.70) : int(n * 0.85)],
        frame.iloc[int(n * 0.85) :],
    )

    # Random undersampling: keep every fraud, sample the same number of legitimate payments.
    rng = np.random.default_rng(seed)
    pos = train_df[train_df.label == 1]
    neg = train_df[train_df.label == 0]
    neg = neg.iloc[rng.choice(len(neg), size=min(len(neg), len(pos)), replace=False)]
    balanced = pd.concat([pos, neg])

    scaler = StandardScaler().fit(balanced[MODEL_FEATURES])
    clf = LogisticRegression(max_iter=1000).fit(scaler.transform(balanced[MODEL_FEATURES]), balanced.label)

    def predict(df):
        return clf.predict_proba(scaler.transform(df[MODEL_FEATURES]))[:, 1]

    # Threshold: the one with the lowest expected cost on the validation slice.
    valid_scores = predict(valid_df)
    candidates = sorted(set(np.round(np.quantile(valid_scores, np.linspace(0.5, 0.999, 400)), 6)))
    threshold = min(candidates, key=lambda t: expected_cost(valid_df.label.tolist(), valid_scores >= t, cost_ratio))

    test_scores = predict(test_df)
    flagged = test_scores >= threshold
    y = test_df.label.to_numpy()
    tp = int(((y == 1) & flagged).sum())
    metrics = {
        "rows": {
            "train": len(train_df),
            "train_after_undersampling": len(balanced),
            "valid": len(valid_df),
            "test": len(test_df),
        },
        "test_fraud_labels": int(y.sum()),
        "test_pr_auc": round(float(average_precision_score(y, test_scores)), 4),
        "test_roc_auc": round(float(roc_auc_score(y, test_scores)), 4),
        "test_precision": round(tp / max(int(flagged.sum()), 1), 4),
        "test_recall": round(tp / max(int(y.sum()), 1), 4),
        "test_flag_rate": round(float(flagged.mean()), 4),
        "test_expected_cost_per_1k": round(expected_cost(y.tolist(), flagged, cost_ratio), 3),
        "test_cost_per_1k_if_no_model": round(expected_cost(y.tolist(), [False] * len(y), cost_ratio), 3),
    }
    return FraudModel(
        model_version=model_version,
        features=list(MODEL_FEATURES),
        means=[float(x) for x in scaler.mean_],
        scales=[float(x) for x in scaler.scale_],
        coefficients=[float(x) for x in clf.coef_[0]],
        intercept=float(clf.intercept_[0]),
        threshold=float(threshold),
        cost_ratio=cost_ratio,
        metrics=metrics,
    )
