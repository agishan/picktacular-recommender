# Notebook 4: Proving the System Learns

## Purpose

Produce **undeniable evidence** that the recommendation system improves with expert feedback. Structured in three parts: proving the deployed system learns, a deprecated unrealistic simulation, and a realistic item-by-item simulation.

## Prerequisites

Same as Notebook 3:
- `pairs_with_labels.csv` — 3,840 swap pairs with LLM interchangeability labels
- `features.csv` — Engineered features per pair
- `feature_validation.json` — Optimal 7-feature subset from greedy forward selection (0.92 ensemble AUC)

> **Note:** The simulation uses 7 features. The production system uses 8 features (adding `co_occurrence`).
> See `06_results_summary.md § Implementation Status` for all simulation-vs-production differences.

---

## Part I: The Deployed System — Adaptive Threshold Learning

### What It Simulates

The **surgeon-count threshold mechanism** (`logic.py: recompute_category_thresholds`). Note: the production system has since replaced surgeon-count visibility filtering with **percentile-based filtering** on `feature_score` (`logic.py: apply_percentile_visibility`). The threshold formula is still computed for display/stats but no longer controls which pairs are shown. This simulation remains valid as proof that feedback-driven adaptation works in principle.

1. Expert reviews a swap pair (approve or reject)
2. Category approval rate updates: `approved / (approved + rejected)`
3. Threshold recalculates: `threshold = round(2 + (1 - approval_rate) * 4)` — range [2, 6]
4. Visibility pass: pairs with `total_unique_surgeons < threshold` get hidden; pairs above get restored
5. The candidate pool itself changes — borderline pairs appear or disappear

**Cold start protection:** Threshold stays at 2 until 3+ decisions in that category.

### What It Compares

| Strategy | Learning? | Description |
|----------|-----------|-------------|
| **Adaptive (deployed)** | Yes | Threshold adjusts per category based on feedback |
| **Fixed threshold=2** | No | Always show everything with 2+ surgeons (most permissive) |
| **Fixed threshold=3** | No | Static middle-ground |
| **Fixed threshold=4** | No | Static conservative |
| **Fixed threshold=5** | No | Static very conservative |

### What It Measures

- **Visible set precision** — of the pairs the system would show to a clinician, what fraction are actually interchangeable?
- **Threshold evolution** — how each category's threshold responds to its specific approval/rejection pattern
- **Pairs hidden** — how many low-quality pairs get filtered out as feedback accumulates

### Key Evidence

1. **Adaptive vs Fixed table** — visible set precision at 5%, 10%, 25%, 50%, 75%, 100% of reviews completed. The adaptive strategy should match or beat every fixed threshold because it tunes per-category.

2. **Per-category threshold evolution chart** — dual-axis plots showing threshold (red) adapting over time while visible precision (green) responds. Categories with low approval rates should show rising thresholds; high-approval categories stay permissive.

3. **Worked category walkthrough** — step-by-step narration of the largest category: each review, the approval count, the threshold change, and how many pairs become visible or hidden. Shows the cold start period, the first threshold adjustment, and the ripple effect on the candidate pool.

**Outputs:** `threshold_evolution.png`, `adaptive_vs_fixed.png`

---

## Part II: Learning to Rank — DEPRECATED

> **DEPRECATED**: Part II used an unrealistic simulation protocol that treated all 3,840 pairs
> as a global pool, selecting one pair at a time. In reality, experts browse item-by-item and
> review all alternatives for a selected item in batch. Results preserved for reference but
> superseded by Part III.

---

## Part III: Realistic Simulation — Item-by-Item Review

Part I proves the deployed system learns *what to show* (filtering). Part III tests whether
**learning-based rankers** can improve *how to order* the visible pairs under the **actual
user workflow**: item-by-item browsing with batch alternative review.

### Simulation Protocol (Matches Production)

1. Algorithm scores all unreviewed pairs, groups by item, selects the item with highest max score
2. All alternatives for that item are ranked and displayed (order locked at page render)
3. Expert reviews alternatives top-to-bottom; model updates after each approve/reject
4. Expert moves to next item
5. ~227 item visits cover all 3,840 pairs (~17 alternatives per visit on average)

### Algorithms Compared

| Algorithm | Learning? | How It Works |
|-----------|-----------|--------------|
| **Current System** | No | Alternatives sorted by price difference (matching frontend default) |
| **Random** | No | Shuffled order — lower bound |
| **Static Heuristic** | No | Equal-weighted feature sum — shows feature value without learning |
| **LinUCB** | Yes | Per-category contextual bandit; learns feature weights with UCB exploration |
| **Lin Thompson** | Yes | Per-category Linear Thompson Sampling; samples from posterior over weights |
| **Online Logistic** | Yes | Global SGD logistic model; learns a single weight vector from all feedback |

### Evidence

**Learning Curves** — Rolling precision (window=100) over review steps. Output: `realistic_learning_curves.png`

**Statistical Tests** — Three tests (Spearman trend, Mann-Whitney, Permutation). **PROVEN** = 2+ passed.

**Freeze Ablation** — Fork at 50%, continued vs frozen. Strongest evidence of learning.

**Combined Figure** — 4-panel evidence summary. Output: `realistic_proving_learning.png`

---

## All Outputs

| File | Part | Description |
|------|------|-------------|
| `threshold_evolution.png` | I | Per-category threshold + precision dual-axis charts |
| `adaptive_vs_fixed.png` | I | Adaptive vs all fixed thresholds comparison |
| `realistic_learning_curves.png` | III | Rolling precision, all 6 algorithms (realistic protocol) |
| `realistic_proving_learning.png` | III | Combined 4-panel evidence figure (realistic protocol) |
| `proving_learning_results.json` | All | All numerical results |
