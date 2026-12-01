"""
Linear Thompson Sampling for swap pair ranking.

Per-category Bayesian linear regression model that learns which features
predict expert approval. Updates online after each approve/reject decision.

Reference: docs/simulations/03_linucb_simulation.ipynb
"""

import json
import sqlite3
from typing import Optional

import numpy as np

from features import FEATURE_NAMES, compute_features, compute_feature_score

N_FEATURES = len(FEATURE_NAMES)


class LinThompsonModel:
    """Per-category Linear Thompson Sampling model.

    Maintains a Bayesian linear regression posterior:
        B = I + sum(x_i * x_i')   (precision matrix)
        f = sum(r_i * x_i)        (reward-weighted feature sums)
        mu = B_inv @ f             (posterior mean)
        v = exploration parameter

    Scoring: sample theta ~ N(mu, v^2 * B_inv), return X @ theta
    """

    def __init__(
        self,
        b_matrix: Optional[np.ndarray] = None,
        f_vector: Optional[np.ndarray] = None,
        n_updates: int = 0,
        v_param: float = 0.1,
    ):
        self.B = b_matrix if b_matrix is not None else np.eye(N_FEATURES)
        # Cold-start prior: equal weight 1/N per feature so initial ranking_score
        # equals the static feature_score (equal-weighted average of 8 features).
        self.f = f_vector if f_vector is not None else np.full(N_FEATURES, 1.0 / N_FEATURES)
        self.n_updates = n_updates
        self.v = v_param

    @property
    def B_inv(self) -> np.ndarray:
        return np.linalg.inv(self.B)

    @property
    def mu(self) -> np.ndarray:
        return self.B_inv @ self.f

    def update(self, x: np.ndarray, reward: float) -> None:
        """Update posterior with a single observation."""
        self.B += np.outer(x, x)
        self.f += reward * x
        self.n_updates += 1

    def score_batch(self, X: np.ndarray) -> np.ndarray:
        """Sample theta from posterior and compute scores for all rows in X."""
        B_inv = self.B_inv
        mu = B_inv @ self.f
        try:
            theta = np.random.multivariate_normal(mu, self.v**2 * B_inv)
        except np.linalg.LinAlgError:
            theta = mu
        return X @ theta

    def get_weights(self) -> dict:
        """Return learned feature weights as a dict."""
        mu = self.mu
        return {name: float(mu[i]) for i, name in enumerate(FEATURE_NAMES)}

    def get_confidence(self) -> float:
        """Return confidence score (0-1). Higher = less uncertainty."""
        B_inv = self.B_inv
        mean_var = np.mean(np.diag(B_inv))
        return float(max(0.0, min(1.0, 1.0 - mean_var)))


def _model_to_json(model: LinThompsonModel) -> tuple:
    """Serialize model to (b_matrix_json, f_vector_json, n_updates, v_param)."""
    b_json = json.dumps(model.B.flatten().tolist())
    f_json = json.dumps(model.f.tolist())
    return b_json, f_json, model.n_updates, model.v


def _model_from_row(row) -> LinThompsonModel:
    """Deserialize model from a database row."""
    b_flat = json.loads(row["b_matrix"])
    f_vec = json.loads(row["f_vector"])
    return LinThompsonModel(
        b_matrix=np.array(b_flat).reshape(N_FEATURES, N_FEATURES),
        f_vector=np.array(f_vec),
        n_updates=row["n_updates"],
        v_param=row["v_param"],
    )


def load_model(conn: sqlite3.Connection, category: str) -> LinThompsonModel:
    """Load model for a category, returning identity prior if not found."""
    row = conn.execute(
        "SELECT b_matrix, f_vector, n_updates, v_param FROM lin_thompson_models WHERE category = ?",
        (category,),
    ).fetchone()
    if row:
        return _model_from_row(row)
    return LinThompsonModel()


def save_model(conn: sqlite3.Connection, category: str, model: LinThompsonModel) -> None:
    """Upsert model to database."""
    b_json, f_json, n_updates, v_param = _model_to_json(model)
    conn.execute(
        """
        INSERT INTO lin_thompson_models (category, b_matrix, f_vector, n_updates, v_param, updated_at)
        VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(category) DO UPDATE SET
            b_matrix = excluded.b_matrix,
            f_vector = excluded.f_vector,
            n_updates = excluded.n_updates,
            v_param = excluded.v_param,
            updated_at = excluded.updated_at
        """,
        (category, b_json, f_json, n_updates, v_param),
    )


def update_and_rerank(
    conn: sqlite3.Connection,
    category: str,
    swap_id: int,
    reward: float,
) -> None:
    """Update model with feedback and re-score all undecided pairs in category.

    1. Load model for category
    2. Get feature vector for the reviewed pair
    3. Update B and f with the feedback
    4. Save model
    5. Re-score all undecided pairs in category
    6. Update ranking_score column
    """
    # Get feature vector for the reviewed swap
    _feat_cols = ", ".join(f"feat_{name}" for name in FEATURE_NAMES)
    feat_row = conn.execute(
        f"SELECT {_feat_cols} FROM swaps WHERE id = ?",
        (swap_id,),
    ).fetchone()

    if not feat_row or feat_row["feat_overlap_coeff"] is None:
        return

    x = np.array([feat_row[f"feat_{name}"] or 0.0 for name in FEATURE_NAMES])

    # Load, update, save model
    model = load_model(conn, category)
    model.update(x, reward)
    save_model(conn, category, model)

    # Re-score all undecided pairs in this category
    undecided = conn.execute(
        f"""SELECT id, {_feat_cols}
           FROM swaps
           WHERE category = ? AND is_approved = 0 AND is_rejected = 0
                 AND feat_overlap_coeff IS NOT NULL""",
        (category,),
    ).fetchall()

    if not undecided:
        return

    ids = [row["id"] for row in undecided]
    X = np.array([
        [row[f"feat_{name}"] or 0.0 for name in FEATURE_NAMES]
        for row in undecided
    ])

    scores = model.score_batch(X)

    for swap_db_id, score in zip(ids, scores):
        conn.execute(
            "UPDATE swaps SET ranking_score = ? WHERE id = ?",
            (float(score), swap_db_id),
        )


def log_ranking_analytics(
    conn: sqlite3.Connection,
    category: str,
    event_type: str,
    swap_id: int,
    ranking_score: Optional[float],
    feature_score: Optional[float],
    rank_position: Optional[int],
    n_visible: Optional[int],
    model_n_updates: int,
    weight_snapshot: Optional[dict] = None,
) -> None:
    """Log a ranking analytics event."""
    conn.execute(
        """INSERT INTO ranking_analytics
           (category, event_type, swap_id, ranking_score, feature_score,
            rank_position, n_visible, model_n_updates, weight_snapshots)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            category,
            event_type,
            swap_id,
            ranking_score,
            feature_score,
            rank_position,
            n_visible,
            model_n_updates,
            json.dumps(weight_snapshot) if weight_snapshot else None,
        ),
    )


def get_ranking_analytics(conn: sqlite3.Connection) -> dict:
    """Compute ranking analytics summary."""
    total = conn.execute("SELECT COUNT(*) as c FROM ranking_analytics").fetchone()["c"]
    if total == 0:
        return {"overall": {"total_reviews": 0}, "by_category": {}, "learning_trend": []}

    approved = conn.execute(
        "SELECT COUNT(*) as c FROM ranking_analytics WHERE event_type = 'approve'"
    ).fetchone()["c"]

    avg_rank_approved = conn.execute(
        "SELECT AVG(rank_position) as v FROM ranking_analytics WHERE event_type = 'approve' AND rank_position IS NOT NULL"
    ).fetchone()["v"]

    avg_rank_rejected = conn.execute(
        "SELECT AVG(rank_position) as v FROM ranking_analytics WHERE event_type = 'reject' AND rank_position IS NOT NULL"
    ).fetchone()["v"]

    # By category
    cat_rows = conn.execute(
        """SELECT category,
                  COUNT(*) as reviews,
                  SUM(CASE WHEN event_type = 'approve' THEN 1 ELSE 0 END) as approvals,
                  MAX(model_n_updates) as model_updates
           FROM ranking_analytics GROUP BY category"""
    ).fetchall()

    by_category = {}
    for r in cat_rows:
        cat = r["category"]
        reviews = r["reviews"]
        approvals = r["approvals"]
        # Precision@5: approval rate in first 5 reviews
        p5 = conn.execute(
            """SELECT CAST(SUM(CASE WHEN event_type = 'approve' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) as p
               FROM (SELECT event_type FROM ranking_analytics WHERE category = ? ORDER BY created_at LIMIT 5)""",
            (cat,),
        ).fetchone()["p"]
        by_category[cat] = {
            "reviews": reviews,
            "approval_rate": round(approvals / reviews, 3) if reviews else 0,
            "model_updates": r["model_updates"],
            "precision_at_5": round(p5, 3) if p5 else 0,
        }

    # Learning trend (buckets of 10 reviews)
    all_rows = conn.execute(
        "SELECT event_type FROM ranking_analytics ORDER BY created_at"
    ).fetchall()
    trend = []
    bucket_size = 10
    for i in range(0, len(all_rows), bucket_size):
        bucket = all_rows[i : i + bucket_size]
        approvals = sum(1 for r in bucket if r["event_type"] == "approve")
        label = f"{i + 1}-{i + len(bucket)}"
        trend.append({"bucket": label, "approval_rate": round(approvals / len(bucket), 3)})

    return {
        "overall": {
            "total_reviews": total,
            "approval_rate": round(approved / total, 3) if total else 0,
            "avg_rank_of_approved": round(avg_rank_approved, 1) if avg_rank_approved else None,
            "avg_rank_of_rejected": round(avg_rank_rejected, 1) if avg_rank_rejected else None,
        },
        "by_category": by_category,
        "learning_trend": trend,
    }


def get_model_weights(conn: sqlite3.Connection) -> dict:
    """Return learned feature weights for all categories."""
    rows = conn.execute(
        "SELECT category, b_matrix, f_vector, n_updates, v_param FROM lin_thompson_models"
    ).fetchall()

    by_category = {}
    for row in rows:
        model = _model_from_row(row)
        weights = model.get_weights()
        sorted_features = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)
        top_features = [name for name, _ in sorted_features[:3]]

        by_category[row["category"]] = {
            "n_updates": row["n_updates"],
            "weights": {k: round(v, 4) for k, v in weights.items()},
            "top_features": top_features,
            "confidence": round(model.get_confidence(), 3),
        }

    return {"by_category": by_category}
