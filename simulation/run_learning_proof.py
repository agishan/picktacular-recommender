#!/usr/bin/env python3
"""
Learning proof simulation: does Lin Thompson find interchangeable pairs faster
than a static heuristic that uses the same features but never learns?

Metric: cumulative recall -- how many interchangeable pairs found after k reviews.
This is monotonically increasing, smooth, and directly interpretable.

Methods compared:
  - Random: shuffled order (lower bound)
  - Static Heuristic: equal-weighted feature sum, no learning
  - Lin Thompson: Bayesian posterior sampling, learns from each review

If learning helps, Thompson's cumulative curve should pull ahead of Static's.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).parent / "results"
FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

pairs_df = pd.read_csv(RESULTS_DIR / "pairs_with_labels.csv")
all_features = pd.read_csv(RESULTS_DIR / "features.csv")
co_occ = pd.read_csv(RESULTS_DIR / "co_occurrence_values.csv")

with open(RESULTS_DIR / "feature_validation.json") as f:
    feat_val = json.load(f)

FEATURE_NAMES = feat_val["selected_features"] + ["co_occurrence"]
all_features["co_occurrence"] = co_occ["co_occurrence"].values

y = pairs_df["is_interchangeable"].values
X = all_features[FEATURE_NAMES].values
cats = pairs_df["category"].values
exclusivity = pairs_df["exclusivity_score"].values

N_FEATURES = X.shape[1]

TARGET_CATS = sorted(
    [c for c in np.unique(cats) if y[cats == c].sum() >= 4],
    key=lambda c: -y[cats == c].sum(),
)

print(f"Categories ({len(TARGET_CATS)}):")
for c in TARGET_CATS:
    m = cats == c
    print(f"  {c}: {m.sum()} pairs, {y[m].sum()} interchangeable ({y[m].mean():.1%})")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class LinThompsonModel:
    def __init__(self, d, v=0.1):
        self.d = d
        self.v = v
        self.B = np.eye(d)
        self.f = np.full(d, 1.0 / d)

    def score(self, X_batch, rng):
        B_inv = np.linalg.inv(self.B)
        mu = B_inv @ self.f
        try:
            theta = rng.multivariate_normal(mu, self.v**2 * B_inv)
        except np.linalg.LinAlgError:
            theta = mu
        return X_batch @ theta

    def update(self, x, reward):
        self.B += np.outer(x, x)
        self.f += reward * x


# ---------------------------------------------------------------------------
# Simulation: cumulative recall curves
# ---------------------------------------------------------------------------

def simulate_category(cat, n_trials=20):
    """
    Run sequential review for each method and return cumulative recall curves.
    Each method picks the highest-scored unseen pair at each step.
    """
    mask = cats == cat
    cat_y = y[mask]
    cat_X = X[mask]
    cat_excl = exclusivity[mask]
    n = mask.sum()
    n_inter = int(cat_y.sum())
    d = N_FEATURES

    static_scores = cat_X.mean(axis=1)

    methods = {}

    for method_name in ["Random", "Static Heuristic", "Lin Thompson"]:
        trial_curves = []

        for trial in range(n_trials):
            rng = np.random.RandomState(trial)
            cumulative = np.zeros(n, dtype=int)
            found = 0

            if method_name == "Random":
                order = rng.permutation(n)
                for step, idx in enumerate(order):
                    found += cat_y[idx]
                    cumulative[step] = found

            elif method_name == "Static Heuristic":
                # Add tiny noise to break ties consistently across trials
                scores = static_scores + rng.uniform(0, 1e-10, n)
                order = np.argsort(-scores)
                for step, idx in enumerate(order):
                    found += cat_y[idx]
                    cumulative[step] = found

            elif method_name == "Lin Thompson":
                model = LinThompsonModel(d, v=0.1)
                avail = np.ones(n, dtype=bool)
                for step in range(n):
                    avail_idx = np.where(avail)[0]
                    if len(avail_idx) == 0:
                        break
                    sc = model.score(cat_X[avail_idx], rng)
                    best_local = np.argmax(sc)
                    best_global = avail_idx[best_local]
                    avail[best_global] = False
                    reward = cat_y[best_global]
                    found += reward
                    cumulative[step] = found
                    model.update(cat_X[best_global], reward)

            trial_curves.append(cumulative[:n].astype(float))

        # Average across trials
        methods[method_name] = np.mean(trial_curves, axis=0)

    return {
        "n_pairs": n,
        "n_interchangeable": n_inter,
        "rate": n_inter / n,
        "methods": methods,
    }


# ---------------------------------------------------------------------------
# Run simulations
# ---------------------------------------------------------------------------

N_TRIALS = 20
results = {}

for cat in TARGET_CATS:
    print(f"Running {cat}...")
    results[cat] = simulate_category(cat, n_trials=N_TRIALS)

# ---------------------------------------------------------------------------
# Print summary table
# ---------------------------------------------------------------------------

print("\n" + "=" * 95)
print("CUMULATIVE RECALL: Interchangeable pairs found after k reviews (avg over 20 trials)")
print("=" * 95)

for cat in TARGET_CATS:
    res = results[cat]
    n = res["n_pairs"]
    n_inter = res["n_interchangeable"]
    print(f"\n{cat} ({n} pairs, {n_inter} interchangeable, {res['rate']:.1%} rate)")
    print(f"  {'Reviews':<10}", end="")
    for m in ["Random", "Static Heuristic", "Lin Thompson"]:
        print(f"  {m:>18}", end="")
    print(f"  {'Thompson lift':>14}")
    print(f"  {'-'*75}")

    checkpoints = [5, 10, 15, 20, 25, 30, 50, 75, 100]
    for k in checkpoints:
        if k > n:
            break
        print(f"  {k:<10}", end="")
        vals = {}
        for m in ["Random", "Static Heuristic", "Lin Thompson"]:
            v = res["methods"][m][k - 1]  # 0-indexed
            vals[m] = v
            print(f"  {v:>14.1f}/{n_inter}", end="")
        # Lift: how many more does Thompson find vs Static?
        if vals["Static Heuristic"] > 0:
            lift = vals["Lin Thompson"] / vals["Static Heuristic"]
            print(f"  {lift:>12.2f}x", end="")
        print()

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

COLORS = {
    "Random": "#999999",
    "Static Heuristic": "#E67E22",
    "Lin Thompson": "#2980B9",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "Does Lin Thompson Learn? Cumulative Interchangeable Pairs Found vs. Reviews",
    fontsize=14, fontweight="bold", y=0.98,
)

for idx, cat in enumerate(TARGET_CATS):
    ax = axes[idx // 2][idx % 2]
    res = results[cat]
    n = res["n_pairs"]
    n_inter = res["n_interchangeable"]

    # X-axis: number of reviews (1-indexed)
    # Truncate to first 150 reviews or when all positives found, whichever is smaller
    max_x = min(n, 150)
    x = np.arange(1, max_x + 1)

    for method_name in ["Random", "Static Heuristic", "Lin Thompson"]:
        curve = res["methods"][method_name][:max_x]
        style = "--" if method_name == "Random" else "-"
        lw = 1.5 if method_name == "Random" else 2.5
        ax.plot(x, curve, style, color=COLORS[method_name], linewidth=lw, label=method_name)

    # Reference line: total interchangeable
    ax.axhline(y=n_inter, color="black", linestyle=":", linewidth=1, alpha=0.4)
    ax.text(max_x * 0.75, n_inter + 0.3, f"Total = {n_inter}", fontsize=8, alpha=0.5)

    # Expected line for random
    expected_x = np.array([0, max_x])
    expected_y = expected_x * res["rate"]
    ax.plot(expected_x, expected_y, ":", color="#999999", linewidth=1, alpha=0.4)

    ax.set_title(f"{cat}\n({n} pairs, {n_inter} interchangeable, {res['rate']:.1%} base rate)",
                 fontsize=11)
    ax.set_xlabel("Number of Reviews", fontsize=10)
    ax.set_ylabel("Interchangeable Pairs Found", fontsize=10)
    ax.set_xlim(0, max_x)
    ax.set_ylim(0, n_inter * 1.15)
    ax.grid(True, alpha=0.2)

    # Annotate the gap at a key checkpoint
    cp = min(50, max_x - 1)
    t_val = res["methods"]["Lin Thompson"][cp]
    s_val = res["methods"]["Static Heuristic"][cp]
    if t_val > s_val and t_val > 0:
        gap = t_val - s_val
        ax.annotate(
            f"+{gap:.1f} more\nfound",
            xy=(cp + 1, (t_val + s_val) / 2),
            fontsize=8, color="#2980B9", fontweight="bold",
            ha="left",
        )

# Shared legend at bottom
legend_elements = [
    Line2D([0], [0], color=COLORS["Random"], linestyle="--", linewidth=1.5, label="Random (baseline)"),
    Line2D([0], [0], color=COLORS["Static Heuristic"], linewidth=2.5, label="Static Heuristic (no learning)"),
    Line2D([0], [0], color=COLORS["Lin Thompson"], linewidth=2.5, label="Lin Thompson (learns from feedback)"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=3, fontsize=11,
           bbox_to_anchor=(0.5, 0.01), frameon=True)

plt.tight_layout(rect=[0, 0.06, 1, 0.95])
fig_path = FIGURES_DIR / "learning_proof_cumulative_recall.png"
fig.savefig(fig_path, dpi=180, bbox_inches="tight")
print(f"\nFigure saved to {fig_path}")
plt.close()


# ---------------------------------------------------------------------------
# Second figure: Thompson lift over Static (ratio over time)
# ---------------------------------------------------------------------------

fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
fig2.suptitle(
    "Learning Lift: Lin Thompson / Static Heuristic (cumulative recall ratio)",
    fontsize=14, fontweight="bold", y=0.98,
)

for idx, cat in enumerate(TARGET_CATS):
    ax = axes2[idx // 2][idx % 2]
    res = results[cat]
    n = res["n_pairs"]
    n_inter = res["n_interchangeable"]

    max_x = min(n, 150)
    x = np.arange(1, max_x + 1)

    thompson = res["methods"]["Lin Thompson"][:max_x]
    static = res["methods"]["Static Heuristic"][:max_x]

    # Compute ratio, handling division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(static > 0, thompson / static, np.nan)

    # Smooth with rolling mean for readability
    window = 5
    if len(ratio) >= window:
        kernel = np.ones(window) / window
        ratio_smooth = np.convolve(ratio, kernel, mode="same")
        # Fix edges
        ratio_smooth[:window//2] = ratio[:window//2]
        ratio_smooth[-(window//2):] = ratio[-(window//2):]
    else:
        ratio_smooth = ratio

    ax.plot(x, ratio_smooth, color="#2980B9", linewidth=2)
    ax.axhline(y=1.0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.fill_between(x, 1.0, ratio_smooth,
                    where=ratio_smooth > 1.0, alpha=0.15, color="#2980B9")
    ax.fill_between(x, 1.0, ratio_smooth,
                    where=ratio_smooth < 1.0, alpha=0.15, color="#E67E22")

    ax.set_title(f"{cat} ({n_inter} interchangeable)", fontsize=11)
    ax.set_xlabel("Number of Reviews", fontsize=10)
    ax.set_ylabel("Thompson / Static (recall ratio)", fontsize=10)
    ax.set_xlim(0, max_x)
    ax.set_ylim(0, max(2.0, np.nanmax(ratio_smooth) * 1.1) if not np.all(np.isnan(ratio_smooth)) else 2.0)
    ax.grid(True, alpha=0.2)

    # Annotate
    ax.text(max_x * 0.6, 1.05, "Thompson better", fontsize=8, color="#2980B9", alpha=0.6)
    ax.text(max_x * 0.6, 0.90, "Static better", fontsize=8, color="#E67E22", alpha=0.6)

plt.tight_layout(rect=[0, 0.02, 1, 0.95])
fig2_path = FIGURES_DIR / "learning_lift_ratio.png"
fig2.savefig(fig2_path, dpi=180, bbox_inches="tight")
print(f"Figure saved to {fig2_path}")
plt.close()


# ---------------------------------------------------------------------------
# Export JSON
# ---------------------------------------------------------------------------

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


export = {"metadata": {"n_trials": N_TRIALS, "features": FEATURE_NAMES}}
for cat in TARGET_CATS:
    res = results[cat]
    export[cat] = {
        "n_pairs": res["n_pairs"],
        "n_interchangeable": res["n_interchangeable"],
        "rate": res["rate"],
        "cumulative_recall": {
            m: res["methods"][m].tolist() for m in res["methods"]
        },
    }

output_path = RESULTS_DIR / "learning_proof_results.json"
with open(output_path, "w") as f:
    json.dump(export, f, indent=2, cls=NumpyEncoder)
print(f"Results saved to {output_path}")
print("Done.")
