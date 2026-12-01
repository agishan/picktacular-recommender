#!/usr/bin/env python3
"""
Simulation comparing ranking algorithms for swap pair recommendation.

Matches the deployed system:
  - 8 features (7 validated + co_occurrence)
  - Lin Thompson with v=0.1 and warm-start prior f=[1/8,...,1/8]
  - Per-category protocol: clinician reviews within one category at a time
    (matches production UI where you select surgery -> category -> review)

Baselines:
  1. Current System (Jaccard) -- rank by exclusivity_score
  2. Random -- shuffled order
  3. Static Heuristic -- equal-weighted feature sum (no learning)

Learning algorithms:
  4. LinUCB (a=0.5) -- deterministic UCB exploration
  5. Lin Thompson (v=0.1, warm prior) -- Bayesian posterior sampling (deployed)

Usage:
    python run_simulation.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).parent / "results"
FIGURES_DIR = Path(__file__).parent / "figures"

pairs_df = pd.read_csv(RESULTS_DIR / "pairs_with_labels.csv")
all_features = pd.read_csv(RESULTS_DIR / "features.csv")
co_occ = pd.read_csv(RESULTS_DIR / "co_occurrence_values.csv")

with open(RESULTS_DIR / "feature_validation.json") as f:
    feat_val = json.load(f)

# 8 features: 7 validated + co_occurrence (matches production backend/features.py)
FEATURE_NAMES = feat_val["selected_features"] + ["co_occurrence"]
all_features["co_occurrence"] = co_occ["co_occurrence"].values

y = pairs_df["is_interchangeable"].values
X = all_features[FEATURE_NAMES].values
cats = pairs_df["category"].values
exclusivity = pairs_df["exclusivity_score"].values

N_PAIRS = len(y)
N_FEATURES = X.shape[1]
BASE_RATE = y.mean()

print(f"Loaded {N_PAIRS} pairs, {N_FEATURES} features")
print(f"Features: {FEATURE_NAMES}")
print(f"Base rate: {BASE_RATE:.1%} interchangeable ({y.sum()} / {N_PAIRS})")

# Categories with interchangeable pairs (the ones where ranking matters)
TARGET_CATS = sorted(
    [c for c in np.unique(cats) if y[cats == c].sum() > 0],
    key=lambda c: -y[cats == c].sum(),
)
print(f"Categories with interchangeable pairs: {len(TARGET_CATS)}")
for c in TARGET_CATS:
    m = cats == c
    print(f"  {c}: {m.sum()} pairs, {y[m].sum()} interchangeable ({y[m].mean():.1%})")

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class LinUCBModel:
    """Per-category LinUCB with deterministic UCB exploration."""

    def __init__(self, d, alpha=0.5):
        self.d = d
        self.alpha = alpha
        self.A = np.eye(d)
        self.b = np.zeros(d)
        self.A_inv = np.eye(d)

    def score(self, X_batch):
        theta = self.A_inv @ self.b
        exploit = X_batch @ theta
        explore = self.alpha * np.sqrt(
            np.einsum("ij,jk,ik->i", X_batch, self.A_inv, X_batch)
        )
        return exploit + explore

    def update(self, x, reward):
        self.A += np.outer(x, x)
        self.b += reward * x
        self.A_inv = np.linalg.inv(self.A)


class LinThompsonModel:
    """Per-category Linear Thompson Sampling -- matches backend/lin_thompson.py."""

    def __init__(self, d, v=0.1):
        self.d = d
        self.v = v
        self.B = np.eye(d)
        # Warm-start prior: f = [1/d, ..., 1/d] so initial score = feature_score
        self.f = np.full(d, 1.0 / d)

    @property
    def B_inv(self):
        return np.linalg.inv(self.B)

    def score(self, X_batch, rng):
        B_inv = self.B_inv
        mu = B_inv @ self.f
        try:
            theta = rng.multivariate_normal(mu, self.v**2 * B_inv)
        except np.linalg.LinAlgError:
            theta = mu
        return X_batch @ theta

    def update(self, x, reward):
        self.B += np.outer(x, x)
        self.f += reward * x

    def get_weights(self):
        mu = self.B_inv @ self.f
        return {name: float(mu[i]) for i, name in enumerate(FEATURE_NAMES)}


# ---------------------------------------------------------------------------
# Per-category simulation (matches deployed UI)
# ---------------------------------------------------------------------------


def run_category_simulation(method, cat, seed=0):
    """
    Simulate sequential review within a single category.

    The clinician reviews pairs one at a time. The algorithm picks the
    highest-scored unreviewed pair. Learning methods update after each review.

    Returns: (rewards_list, model_or_None)
    """
    rng = np.random.RandomState(seed)
    mask = cats == cat
    cat_y = y[mask]
    cat_X = X[mask]
    cat_excl = exclusivity[mask]
    n = mask.sum()
    d = N_FEATURES

    if method == "current":
        scores = cat_excl + rng.uniform(0, 1e-10, n)
        order = np.argsort(-scores)
        return cat_y[order].tolist(), None

    elif method == "random":
        order = rng.permutation(n)
        return cat_y[order].tolist(), None

    elif method == "static":
        scores = cat_X.mean(axis=1)
        order = np.argsort(-scores)
        return cat_y[order].tolist(), None

    elif method == "linucb":
        model = LinUCBModel(d, alpha=0.5)
        avail = np.ones(n, dtype=bool)
        rewards = []
        for _ in range(n):
            avail_idx = np.where(avail)[0]
            if len(avail_idx) == 0:
                break
            sc = model.score(cat_X[avail_idx])
            best = avail_idx[np.argmax(sc)]
            avail[best] = False
            r = cat_y[best]
            rewards.append(r)
            model.update(cat_X[best], r)
        return rewards, model

    elif method == "lin_thompson":
        model = LinThompsonModel(d, v=0.1)
        avail = np.ones(n, dtype=bool)
        rewards = []
        for _ in range(n):
            avail_idx = np.where(avail)[0]
            if len(avail_idx) == 0:
                break
            sc = model.score(cat_X[avail_idx], rng)
            best = avail_idx[np.argmax(sc)]
            avail[best] = False
            r = cat_y[best]
            rewards.append(r)
            model.update(cat_X[best], r)
        return rewards, model

    else:
        raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def precision_at_k(rewards, k):
    """Fraction of first k reviews that were interchangeable."""
    if k > len(rewards):
        k = len(rewards)
    return float(np.mean(rewards[:k])) if k > 0 else 0.0


def found_at_k(rewards, k):
    """Number of interchangeable pairs found in first k reviews."""
    if k > len(rewards):
        k = len(rewards)
    return float(np.sum(rewards[:k]))


def compute_learning_tests(rewards):
    """Statistical tests for learning trend."""
    rewards = np.array(rewards, dtype=float)
    n = len(rewards)
    if n < 10:
        return {"spearman_rho": 0, "spearman_p": 1, "mann_whitney_p": 1, "verdict": "too few"}

    mid = n // 2
    first_half = rewards[:mid]
    second_half = rewards[mid:]

    rho, rho_p = sp_stats.spearmanr(np.arange(n), rewards)

    try:
        _, mw_p = sp_stats.mannwhitneyu(second_half, first_half, alternative="greater")
    except ValueError:
        mw_p = 1.0

    checks = sum([rho > 0 and rho_p < 0.05, mw_p < 0.05])
    verdict = "PROVEN" if checks >= 2 else ("weak" if checks == 1 else "none")

    return {
        "first_half_precision": float(np.mean(first_half)),
        "second_half_precision": float(np.mean(second_half)),
        "spearman_rho": float(rho),
        "spearman_p": float(rho_p),
        "mann_whitney_p": float(mw_p),
        "checks_passed": checks,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Run simulations
# ---------------------------------------------------------------------------

N_TRIALS = 10
METHODS = ["current", "random", "static", "linucb", "lin_thompson"]
LABELS = {
    "current": "Current System (Jaccard)",
    "random": "Random",
    "static": "Static Heuristic",
    "linucb": "LinUCB (a=0.5)",
    "lin_thompson": "Lin Thompson (v=0.1, deployed)",
}

# Store all results
category_results = {}  # cat -> method -> {metrics, tests}
aggregate_results = {}  # method -> aggregated across categories

for cat in TARGET_CATS:
    cat_mask = cats == cat
    n_pairs = cat_mask.sum()
    n_inter = y[cat_mask].sum()
    category_results[cat] = {"n_pairs": n_pairs, "n_inter": n_inter, "methods": {}}

    for method in METHODS:
        trial_rewards = []
        saved_model = None
        for trial in range(N_TRIALS):
            rewards, model = run_category_simulation(method, cat, seed=trial)
            trial_rewards.append(rewards)
            if trial == 0:
                saved_model = model

        # Compute per-trial metrics then average
        k_values = [5, 10, 25, 50]
        pk_means = {}
        found_means = {}
        for k in k_values:
            if k <= n_pairs:
                pk_means[k] = float(np.mean([precision_at_k(r, k) for r in trial_rewards]))
                found_means[k] = float(np.mean([found_at_k(r, k) for r in trial_rewards]))

        # Learning tests on trial 0
        tests = compute_learning_tests(trial_rewards[0])

        category_results[cat]["methods"][method] = {
            "precision_at_k": pk_means,
            "found_at_k": found_means,
            "tests": tests,
            "model": saved_model,
        }

# ---------------------------------------------------------------------------
# Aggregate: weighted average across categories (weighted by n_inter)
# ---------------------------------------------------------------------------

print("\n\n")
print("=" * 110)
print("PER-CATEGORY RESULTS")
print("=" * 110)

for cat in TARGET_CATS:
    info = category_results[cat]
    n_pairs = info["n_pairs"]
    n_inter = info["n_inter"]

    print(f"\n{cat} ({n_pairs} pairs, {n_inter} interchangeable, {n_inter/n_pairs:.1%} rate)")
    print("-" * 90)

    k_values = [k for k in [5, 10, 25, 50] if k <= n_pairs]
    header = f"  {'Method':<32}"
    for k in k_values:
        header += f"  P@{k:<4}"
    header += f"  {'Found@25':>10}"
    print(header)

    for method in METHODS:
        data = info["methods"][method]
        row = f"  {LABELS[method]:<32}"
        for k in k_values:
            pk = data["precision_at_k"].get(k, 0)
            row += f"  {pk:.3f}"
        f25 = data["found_at_k"].get(25, data["found_at_k"].get(max(data["found_at_k"].keys()), 0))
        row += f"  {f25:>6.1f}/{n_inter}"
        print(row)


# ---------------------------------------------------------------------------
# Weighted aggregate P@K (weighted by number of interchangeable pairs)
# ---------------------------------------------------------------------------

print("\n\n")
print("=" * 110)
print("WEIGHTED AGGREGATE (weighted by interchangeable pairs per category)")
print("=" * 110)

total_inter = sum(category_results[c]["n_inter"] for c in TARGET_CATS)

header = f"{'Method':<35}"
for k in [5, 10, 25]:
    header += f"  {'P@'+str(k):>8}"
header += f"  {'Found@25':>10}  {'vs Jaccard':>10}"
print(header)
print("-" * 110)

jaccard_found25 = 0
for method in METHODS:
    weighted_pk = {5: 0, 10: 0, 25: 0}
    total_found25 = 0

    for cat in TARGET_CATS:
        info = category_results[cat]
        n_inter = info["n_inter"]
        weight = n_inter / total_inter
        data = info["methods"][method]

        for k in [5, 10, 25]:
            weighted_pk[k] += data["precision_at_k"].get(k, 0) * weight
        total_found25 += data["found_at_k"].get(
            25, data["found_at_k"].get(max(data["found_at_k"].keys()), 0)
        )

    if method == "current":
        jaccard_found25 = total_found25

    row = f"{LABELS[method]:<35}"
    for k in [5, 10, 25]:
        row += f"  {weighted_pk[k]:>8.3f}"
    row += f"  {total_found25:>6.1f}/{total_inter}"
    if jaccard_found25 > 0:
        ratio = total_found25 / jaccard_found25
        row += f"  {ratio:>8.1f}x"
    print(row)

print(f"\nBase rate: {BASE_RATE:.3f} ({int(y.sum())}/{N_PAIRS})")


# ---------------------------------------------------------------------------
# Statistical learning tests per category
# ---------------------------------------------------------------------------

print("\n\n")
print("=" * 110)
print("LEARNING EVIDENCE (per category, trial 0)")
print("=" * 110)

for cat in TARGET_CATS:
    info = category_results[cat]
    if info["n_pairs"] < 20:
        continue
    print(f"\n{cat} ({info['n_pairs']} pairs, {info['n_inter']} interchangeable)")
    header = f"  {'Method':<32}  {'Spearman r':>10}  {'p-value':>8}  {'M-W p':>8}  {'Verdict':>8}"
    print(header)
    for method in METHODS:
        t = info["methods"][method]["tests"]
        label = LABELS[method]
        print(
            f"  {label:<32}  {t['spearman_rho']:>+10.4f}  {t['spearman_p']:>8.4f}"
            f"  {t['mann_whitney_p']:>8.4f}  {t['verdict']:>8}"
        )


# ---------------------------------------------------------------------------
# Learned feature weights
# ---------------------------------------------------------------------------

print("\n\n")
print("=" * 80)
print("LIN THOMPSON LEARNED FEATURE WEIGHTS (trial 0)")
print("=" * 80)

all_thetas = []
for cat in TARGET_CATS:
    model = category_results[cat]["methods"]["lin_thompson"]["model"]
    if model is None:
        continue
    weights = model.get_weights()
    theta = np.array([weights[f] for f in FEATURE_NAMES])
    n_obs = int(np.trace(model.B) - N_FEATURES)
    if n_obs <= 0:
        continue
    all_thetas.append(theta)
    top_idx = np.argsort(-np.abs(theta))[:3]
    top_str = ", ".join(f"{FEATURE_NAMES[i]}={theta[i]:+.3f}" for i in top_idx)
    print(f"  {cat:<25} ({n_obs:>4} obs)  {top_str}")

if all_thetas:
    avg_theta = np.mean(all_thetas, axis=0)
    print(f"\n  Average feature importance:")
    for rank, i in enumerate(np.argsort(-np.abs(avg_theta)), 1):
        bar = "#" * int(abs(avg_theta[i]) * 100)
        print(f"    {rank}. {FEATURE_NAMES[i]:<20} w={avg_theta[i]:+.4f}  {bar}")


# ---------------------------------------------------------------------------
# Export results
# ---------------------------------------------------------------------------


def _serialize_category(cat):
    info = category_results[cat]
    methods = {}
    for method in METHODS:
        data = info["methods"][method]
        methods[LABELS[method]] = {
            "precision_at_k": {str(k): v for k, v in data["precision_at_k"].items()},
            "found_at_k": {str(k): v for k, v in data["found_at_k"].items()},
            "learning_tests": {
                k: v for k, v in data["tests"].items() if k != "model"
            },
        }
    return {
        "n_pairs": int(info["n_pairs"]),
        "n_interchangeable": int(info["n_inter"]),
        "rate": float(info["n_inter"] / info["n_pairs"]),
        "methods": methods,
    }


export = {
    "metadata": {
        "total_pairs": N_PAIRS,
        "base_rate": float(BASE_RATE),
        "n_interchangeable": int(y.sum()),
        "n_trials": N_TRIALS,
        "n_features": N_FEATURES,
        "features": FEATURE_NAMES,
        "protocol": "per-category sequential review (matches production UI)",
        "lin_thompson_params": {"v": 0.1, "prior": "warm (f=1/d)"},
        "linucb_params": {"alpha": 0.5},
    },
    "per_category": {cat: _serialize_category(cat) for cat in TARGET_CATS},
}

# Weighted aggregate
agg = {}
for method in METHODS:
    weighted_pk = {}
    total_found = {}
    for k in [5, 10, 25, 50]:
        w_sum = 0
        f_sum = 0
        for cat in TARGET_CATS:
            info = category_results[cat]
            weight = info["n_inter"] / total_inter
            data = info["methods"][method]
            w_sum += data["precision_at_k"].get(k, 0) * weight
            f_sum += data["found_at_k"].get(k, 0)
        weighted_pk[str(k)] = float(w_sum)
        total_found[str(k)] = float(f_sum)
    agg[LABELS[method]] = {
        "weighted_precision_at_k": weighted_pk,
        "total_found_at_k": total_found,
    }
export["aggregate"] = agg

# Learned weights
if all_thetas:
    avg_theta = np.mean(all_thetas, axis=0)
    export["learned_weights"] = {
        FEATURE_NAMES[i]: float(avg_theta[i]) for i in range(N_FEATURES)
    }

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

output_path = RESULTS_DIR / "simulation_results.json"
with open(output_path, "w") as f:
    json.dump(export, f, indent=2, cls=NumpyEncoder)
print(f"\nResults saved to {output_path}")

print("\nDone.")
