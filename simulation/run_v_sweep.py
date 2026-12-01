#!/usr/bin/env python3
"""
Sweep exploration parameters to find optimal v for Lin Thompson.
Also compares epsilon-greedy as an alternative exploration strategy.

Measures cumulative recall (found@k) across all categories.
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
N_FEATURES = X.shape[1]

TARGET_CATS = sorted(
    [c for c in np.unique(cats) if y[cats == c].sum() >= 4],
    key=lambda c: -y[cats == c].sum(),
)

total_inter = sum(y[cats == c].sum() for c in TARGET_CATS)
print(f"Categories: {len(TARGET_CATS)}, total interchangeable: {total_inter}")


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

    def score_deterministic(self, X_batch):
        B_inv = np.linalg.inv(self.B)
        mu = B_inv @ self.f
        return X_batch @ mu

    def update(self, x, reward):
        self.B += np.outer(x, x)
        self.f += reward * x


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def run_method(cat_y, cat_X, method, params, seed):
    """Run one trial of a method on one category. Returns cumulative found array."""
    n = len(cat_y)
    d = cat_X.shape[1]
    rng = np.random.RandomState(seed)
    cumulative = np.zeros(n)
    found = 0

    if method == "static":
        scores = cat_X.mean(axis=1) + rng.uniform(0, 1e-10, n)
        order = np.argsort(-scores)
        for step, idx in enumerate(order):
            found += cat_y[idx]
            cumulative[step] = found

    elif method == "thompson":
        v = params["v"]
        model = LinThompsonModel(d, v=v)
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

    elif method == "epsilon_greedy":
        eps = params["epsilon"]
        model = LinThompsonModel(d, v=0.0)  # no sampling noise
        avail = np.ones(n, dtype=bool)
        for step in range(n):
            avail_idx = np.where(avail)[0]
            if len(avail_idx) == 0:
                break
            if rng.random() < eps:
                # Explore: pick random
                best_local = rng.randint(len(avail_idx))
            else:
                # Exploit: use learned posterior mean
                sc = model.score_deterministic(cat_X[avail_idx])
                best_local = np.argmax(sc)
            best_global = avail_idx[best_local]
            avail[best_global] = False
            reward = cat_y[best_global]
            found += reward
            cumulative[step] = found
            model.update(cat_X[best_global], reward)

    return cumulative


def aggregate_found_at_k(methods_config, n_trials=20, k_values=[10, 25, 50]):
    """
    For each method config, run across all categories and return
    total found@k (summed across categories, averaged across trials).
    """
    results = {}

    for label, (method, params) in methods_config.items():
        found_at_k = {k: [] for k in k_values}

        for trial in range(n_trials):
            trial_found = {k: 0 for k in k_values}

            for cat in TARGET_CATS:
                mask = cats == cat
                cat_y = y[mask]
                cat_X = X[mask]
                n = mask.sum()

                curve = run_method(cat_y, cat_X, method, params, seed=trial)

                for k in k_values:
                    idx = min(k, n) - 1
                    trial_found[k] += curve[idx]

            for k in k_values:
                found_at_k[k].append(trial_found[k])

        results[label] = {
            k: {"mean": float(np.mean(found_at_k[k])), "std": float(np.std(found_at_k[k]))}
            for k in k_values
        }

    return results


# ---------------------------------------------------------------------------
# V sweep for Thompson
# ---------------------------------------------------------------------------

print("\n" + "=" * 90)
print("V SWEEP: Lin Thompson exploration parameter")
print("=" * 90)

v_values = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]

v_configs = {"Static (no learning)": ("static", {})}
for v in v_values:
    v_configs[f"Thompson v={v}"] = ("thompson", {"v": v})

k_eval = [10, 25, 50, 100]
v_results = aggregate_found_at_k(v_configs, n_trials=20, k_values=k_eval)

print(f"\n{'Method':<25}", end="")
for k in k_eval:
    print(f"  {'Found@'+str(k):>12}", end="")
print(f"  {'vs Static@25':>12}")
print("-" * 90)

static_25 = v_results["Static (no learning)"][25]["mean"]
for label in v_configs:
    r = v_results[label]
    print(f"{label:<25}", end="")
    for k in k_eval:
        print(f"  {r[k]['mean']:>8.1f}/{total_inter}", end="")
    ratio = r[25]["mean"] / static_25 if static_25 > 0 else 0
    print(f"  {ratio:>10.2f}x")

# Find best v
best_v = None
best_found = 0
for v in v_values:
    label = f"Thompson v={v}"
    f25 = v_results[label][25]["mean"]
    if f25 > best_found:
        best_found = f25
        best_v = v

print(f"\nBest v at found@25: v={best_v} ({best_found:.1f}/{total_inter})")
print(f"Static baseline:    {static_25:.1f}/{total_inter}")


# ---------------------------------------------------------------------------
# Epsilon-greedy comparison
# ---------------------------------------------------------------------------

print("\n" + "=" * 90)
print("EPSILON-GREEDY: Alternative exploration strategy")
print("=" * 90)

eps_configs = {
    "Static (no learning)": ("static", {}),
    f"Thompson v={best_v}": ("thompson", {"v": best_v}),
    "Thompson v=0.1 (current)": ("thompson", {"v": 0.1}),
}
for eps in [0.01, 0.05, 0.1, 0.2]:
    eps_configs[f"Eps-greedy e={eps}"] = ("epsilon_greedy", {"epsilon": eps})

eps_results = aggregate_found_at_k(eps_configs, n_trials=20, k_values=k_eval)

print(f"\n{'Method':<30}", end="")
for k in k_eval:
    print(f"  {'Found@'+str(k):>12}", end="")
print(f"  {'vs Static@25':>12}")
print("-" * 95)

for label in eps_configs:
    r = eps_results[label]
    print(f"{label:<30}", end="")
    for k in k_eval:
        print(f"  {r[k]['mean']:>8.1f}/{total_inter}", end="")
    ratio = r[25]["mean"] / static_25 if static_25 > 0 else 0
    print(f"  {ratio:>10.2f}x")


# ---------------------------------------------------------------------------
# Per-category cumulative recall with best v
# ---------------------------------------------------------------------------

print(f"\n\n{'='*90}")
print(f"PER-CATEGORY: Static vs Thompson v={best_v} vs Thompson v=0.1")
print(f"{'='*90}")

per_cat_results = {}
for cat in TARGET_CATS:
    mask = cats == cat
    cat_y = y[mask]
    cat_X = X[mask]
    n = mask.sum()
    n_inter = int(cat_y.sum())

    cat_methods = {}
    for label, method, params in [
        ("Static", "static", {}),
        (f"Thompson v={best_v}", "thompson", {"v": best_v}),
        ("Thompson v=0.1", "thompson", {"v": 0.1}),
    ]:
        trial_curves = []
        for trial in range(20):
            curve = run_method(cat_y, cat_X, method, params, seed=trial)
            trial_curves.append(curve)
        cat_methods[label] = np.mean(trial_curves, axis=0)

    per_cat_results[cat] = {"n": n, "n_inter": n_inter, "methods": cat_methods}

    print(f"\n{cat} ({n} pairs, {n_inter} interchangeable)")
    print(f"  {'Reviews':<10}", end="")
    for label in cat_methods:
        print(f"  {label:>20}", end="")
    print()
    print(f"  {'-'*75}")

    for k in [5, 10, 25, 50]:
        if k > n:
            break
        print(f"  {k:<10}", end="")
        for label in cat_methods:
            v = cat_methods[label][k - 1]
            print(f"  {v:>16.1f}/{n_inter}", end="")
        print()


# ---------------------------------------------------------------------------
# Visualization: V sweep bar chart + per-category curves with best v
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
fig.suptitle("Exploration Parameter Optimization", fontsize=14, fontweight="bold")

# --- Panel 1: V sweep bar chart (found@25) ---
ax = axes[0]
labels_v = [f"v={v}" for v in v_values]
means = [v_results[f"Thompson v={v}"][25]["mean"] for v in v_values]
stds = [v_results[f"Thompson v={v}"][25]["std"] for v in v_values]
colors = ["#2980B9" if v != best_v else "#27AE60" for v in v_values]

bars = ax.bar(range(len(v_values)), means, yerr=stds, color=colors, edgecolor="white",
              capsize=3, alpha=0.85)
ax.axhline(y=static_25, color="#E67E22", linestyle="--", linewidth=2,
           label=f"Static Heuristic ({static_25:.1f})")
ax.set_xticks(range(len(v_values)))
ax.set_xticklabels(labels_v, rotation=45, ha="right", fontsize=9)
ax.set_ylabel(f"Found@25 (out of {total_inter})", fontsize=10)
ax.set_title("Thompson Sampling: v sweep\n(green = best)", fontsize=11)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.2)

# --- Panel 2: Thompson vs Eps-Greedy bar chart (found@25) ---
ax = axes[1]
compare_methods = [
    ("Static", eps_results["Static (no learning)"][25]["mean"]),
    (f"Thomp\nv={best_v}", eps_results[f"Thompson v={best_v}"][25]["mean"]),
    ("Thomp\nv=0.1", eps_results["Thompson v=0.1 (current)"][25]["mean"]),
    ("Eps\ne=0.01", eps_results["Eps-greedy e=0.01"][25]["mean"]),
    ("Eps\ne=0.05", eps_results["Eps-greedy e=0.05"][25]["mean"]),
    ("Eps\ne=0.1", eps_results["Eps-greedy e=0.1"][25]["mean"]),
    ("Eps\ne=0.2", eps_results["Eps-greedy e=0.2"][25]["mean"]),
]
c_labels = [m[0] for m in compare_methods]
c_vals = [m[1] for m in compare_methods]
best_idx = np.argmax(c_vals)
c_colors = ["#27AE60" if i == best_idx else "#2980B9" for i in range(len(c_vals))]
c_colors[0] = "#E67E22"  # Static

ax.bar(range(len(c_vals)), c_vals, color=c_colors, edgecolor="white", alpha=0.85)
ax.set_xticks(range(len(c_vals)))
ax.set_xticklabels(c_labels, fontsize=8)
ax.set_ylabel(f"Found@25 (out of {total_inter})", fontsize=10)
ax.set_title("Thompson vs Epsilon-Greedy\n(green = best overall)", fontsize=11)
ax.grid(axis="y", alpha=0.2)

# --- Panel 3: Per-category cumulative recall with best v ---
ax = axes[2]
cat_colors = {"Suture": "#2980B9", "Electrosurgical": "#E74C3C",
              "Surgical Instruments": "#27AE60", "Dressing": "#9B59B6"}

for cat in TARGET_CATS:
    res = per_cat_results[cat]
    n = res["n"]
    n_inter = res["n_inter"]
    max_x = min(n, 100)
    x = np.arange(1, max_x + 1)

    static_curve = res["methods"]["Static"][:max_x]
    best_curve = res["methods"][f"Thompson v={best_v}"][:max_x]

    color = cat_colors.get(cat, "#333333")
    ax.plot(x, static_curve, "--", color=color, linewidth=1.5, alpha=0.5)
    ax.plot(x, best_curve, "-", color=color, linewidth=2.5, label=cat)

# Custom legend
legend_elements = [
    Line2D([0], [0], color="gray", linestyle="--", linewidth=1.5, label="Static (dashed)"),
    Line2D([0], [0], color="gray", linestyle="-", linewidth=2.5, label=f"Thompson v={best_v} (solid)"),
]
for cat in TARGET_CATS:
    color = cat_colors.get(cat, "#333333")
    legend_elements.append(Line2D([0], [0], color=color, linewidth=2, label=cat))

ax.legend(handles=legend_elements, fontsize=8, loc="upper left")
ax.set_xlabel("Number of Reviews", fontsize=10)
ax.set_ylabel("Interchangeable Pairs Found", fontsize=10)
ax.set_title(f"Per-Category: Static vs Thompson v={best_v}", fontsize=11)
ax.grid(True, alpha=0.2)

plt.tight_layout()
fig_path = FIGURES_DIR / "exploration_optimization.png"
fig.savefig(fig_path, dpi=180, bbox_inches="tight")
print(f"\nFigure saved to {fig_path}")
plt.close()


# ---------------------------------------------------------------------------
# Full cumulative recall figure with optimized v
# ---------------------------------------------------------------------------

COLORS = {
    "Static": "#E67E22",
    f"Thompson v={best_v}": "#27AE60",
    "Thompson v=0.1": "#2980B9",
}

fig, axes_grid = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    f"Cumulative Recall: Optimized Thompson (v={best_v}) vs Static vs Current (v=0.1)",
    fontsize=14, fontweight="bold", y=0.98,
)

for idx, cat in enumerate(TARGET_CATS):
    ax = axes_grid[idx // 2][idx % 2]
    res = per_cat_results[cat]
    n = res["n"]
    n_inter = res["n_inter"]
    max_x = min(n, 150)
    x = np.arange(1, max_x + 1)

    for label in ["Static", f"Thompson v={best_v}", "Thompson v=0.1"]:
        curve = res["methods"][label][:max_x]
        style = "--" if label == "Static" else "-"
        lw = 2 if label == "Static" else 2.5
        ax.plot(x, curve, style, color=COLORS[label], linewidth=lw, label=label)

    ax.axhline(y=n_inter, color="black", linestyle=":", linewidth=1, alpha=0.3)
    ax.set_title(f"{cat}\n({n} pairs, {n_inter} interchangeable, {res['n_inter']/n:.1%} rate)",
                 fontsize=11)
    ax.set_xlabel("Reviews", fontsize=10)
    ax.set_ylabel("Found", fontsize=10)
    ax.set_xlim(0, max_x)
    ax.set_ylim(0, n_inter * 1.15)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=9, loc="upper left")

plt.tight_layout(rect=[0, 0.02, 1, 0.95])
fig2_path = FIGURES_DIR / "optimized_cumulative_recall.png"
fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
print(f"Figure saved to {fig2_path}")
plt.close()


# ---------------------------------------------------------------------------
# Export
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

export = {
    "best_v": best_v,
    "v_sweep": {
        label: v_results[label] for label in v_results
    },
    "epsilon_greedy": {
        label: eps_results[label] for label in eps_results
    },
    "per_category": {
        cat: {
            "n_pairs": per_cat_results[cat]["n"],
            "n_interchangeable": per_cat_results[cat]["n_inter"],
            "cumulative_recall": {
                label: per_cat_results[cat]["methods"][label].tolist()
                for label in per_cat_results[cat]["methods"]
            },
        }
        for cat in TARGET_CATS
    },
}

output_path = RESULTS_DIR / "v_sweep_results.json"
with open(output_path, "w") as f:
    json.dump(export, f, indent=2, cls=NumpyEncoder)
print(f"Results saved to {output_path}")
print("\nDone.")
