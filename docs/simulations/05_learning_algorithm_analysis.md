# Learning Algorithm Analysis — Results Guide

## Overview

This document explains the learning algorithm comparison in Notebook 4 (Part III — the realistic simulation). The goal: determine whether **learning-based rankers** can improve recommendation quality over the current static system by ordering swap pairs so that interchangeable ones are surfaced first.

> **Note:** Part II of the notebook used an unrealistic global-pool protocol and is deprecated.
> Part III simulates the actual user workflow: item-by-item browsing with batch alternative review.

---

## The Algorithms

### Static Baselines (No Learning)

| Algorithm | How It Ranks | Why It's Here |
|-----------|-------------|---------------|
| **Current System (Jaccard)** | Sorts by `exclusivity_score` = 1 - Jaccard(surgeons_A, surgeons_B). Pairs used by non-overlapping surgeon groups rank highest. | This is what the production app does today. 95.8% of pairs score exactly 1.0, so within that tier the order is effectively random. |
| **Random** | Shuffled order | Lower bound — any real algorithm should beat this. |
| **Static Heuristic** | Equal-weighted sum of the 7 selected features | Shows the value of features *without* learning. If this beats the current system, features carry signal; if learners beat this, learning adds further value. |

### Learning Algorithms

| Algorithm | Learns From | Generalizes Across Pairs? | Exploration Strategy |
|-----------|------------|--------------------------|---------------------|
| **LinUCB** | Per-category feature weights | Yes — all pairs in the same supply category share a model | UCB (deterministic upper confidence bonus based on uncertainty) |
| **Thompson Sampling** | Per-pair Beta(alpha, beta) belief | **No** — each pair's belief only updates from its own review | Bayesian sampling from Beta posterior |
| **Lin Thompson** | Per-category feature weights (same structure as LinUCB) | Yes — same as LinUCB | Thompson (samples weight vectors from posterior distribution) |
| **Online Logistic** | Global logistic regression weights via SGD | Yes — one model across ALL categories | None (greedy, no explicit exploration) |

### Key Distinction: LinUCB vs Lin Thompson

Both learn **per-category feature weights** from expert feedback. The difference is how they explore:

- **LinUCB**: `score = x'θ + α√(x'A⁻¹x)` — adds a fixed confidence bonus proportional to uncertainty. Deterministic: same state always produces the same ranking.
- **Lin Thompson**: `score = x'θ̃` where `θ̃ ~ N(μ̂, v²B⁻¹)` — samples weights from the posterior. Randomized: naturally explores more when uncertain, less when confident.

Lin Thompson tends to explore more efficiently because the randomization is proportional to the full posterior covariance, not just the diagonal uncertainty.

### Why Per-Pair Thompson Sampling Is Weak Here

Standard Thompson Sampling maintains a separate Beta distribution per pair. It updates pair *i*'s belief only when pair *i* is reviewed. In this simulation, each pair is reviewed exactly **once** — so each pair gets at most one update. There is no mechanism to transfer learning from one pair to another. This makes it closer to a static ranker with randomized tiebreaking than a true learner.

---

## How to Read the Evidence

### 1. Learning Curves (`learning_curves.png`)

- **X-axis**: number of reviews completed
- **Y-axis**: rolling precision (window=100) — fraction of the last 100 reviewed pairs that were interchangeable
- **What to look for**: Learners' curves should **trend upward** (they get better at finding interchangeable pairs). Static baselines should stay flat.
- **Base rate**: ~2.2% — a flat line at 0.022 means no better than random.

### 2. Per-Category Learning (`per_category_learning.png`)

- Shows LinUCB's precision broken down by individual supply categories
- **What to look for**: Learning should happen *locally* — categories with many pairs and clear feature patterns should show the strongest improvement
- Categories with very few pairs may not show learning (insufficient feedback)

### 3. Statistical Tests

Three tests at increasing rigor, each asking "is the improvement real?":

| Test | Question | Pass Criterion |
|------|----------|---------------|
| **Spearman rank correlation** | Does precision trend upward over time? | ρ > 0, p < 0.05 |
| **Mann-Whitney U** | Is the second half of reviews better than the first half? | p < 0.05 (one-sided) |
| **Permutation test** (10K shuffles) | Is the Q4-Q1 improvement unlikely under random ordering? | p < 0.05 |

An algorithm is marked **PROVEN** to learn if it passes 2+ of these 3 tests.

### 4. Freeze Ablation (`freeze_ablation.png`)

The strongest evidence. At the 50% mark:
- **Fork** the model into two copies
- One **continues learning** from new reviews
- One is **frozen** (uses learned weights but stops updating)
- Both review the remaining 50% of pairs

**If learning matters**: the continued version outperforms the frozen one.
**If learning doesn't matter**: both perform similarly (the model had already converged, or learning wasn't helping).

### 5. Precision@K Comparison

| Metric | What It Means |
|--------|--------------|
| **P@10** | Of the first 10 pairs shown to the expert, how many were interchangeable? |
| **P@30** | Of the first 30? (Most practical — a realistic session size) |
| **P@50, P@100, P@200** | Progressively deeper into the ranked list |

Higher is better. The base rate is ~2.2%, so even modest improvements (e.g., P@30 = 10%) represent a 4-5x improvement over random.

### 6. Worked Example (`pair_score_walkthrough.png`)

Traces a single interchangeable pair through the simulation:
- **Top panel**: The pair's *score* over time — LinUCB's score should rise as similar pairs in the same category get approved
- **Bottom panel**: The pair's *rank* over time — should improve (lower = better) as the model learns

The current system's score stays flat because it never updates.

---

## Interpreting Results

### Expected Outcomes

| Algorithm | Expected Performance | Reasoning |
|-----------|---------------------|-----------|
| Current System | Near base rate (~2.2%) | 95.8% of pairs tie at exclusivity=1.0, so ordering is effectively random |
| Random | Base rate | By definition |
| Static Heuristic | Moderate improvement | Features carry signal (ensemble AUC=0.92) but no adaptation |
| LinUCB | Strong improvement | Per-category feature learning + systematic exploration |
| Thompson Sampling | Marginal at best | No cross-pair generalization, one update per pair |
| Lin Thompson | Strong improvement (potentially best) | Same generalization as LinUCB, more efficient exploration |
| Online Logistic | Moderate improvement | Global model — may underfit category-specific patterns |

### What Matters for the Capstone

1. **Does any learner beat the current system?** — If yes, feature-based ranking adds value beyond Jaccard
2. **Do learners beat the static heuristic?** — If yes, *learning from feedback* adds value beyond just using features statically
3. **Which learner is best?** — Likely LinUCB or Lin Thompson (per-category + features)
4. **Does the freeze ablation confirm learning?** — This is the "undeniable evidence" the advisors want

---

## Connection to the Deployed System

The deployed system now implements the two-system architecture recommended by this analysis:

1. **Percentile filtering** on `feature_score` decides visibility (pair shown or hidden) — this replaced the surgeon-count adaptive thresholds from Part I
2. **Lin Thompson Sampling** orders the visible pairs (best suggestions first) — this replaced the Jaccard-based `exclusivity_score` ranking

The production system uses 8 features (the simulation's 7 plus `co_occurrence`) and a uniform cold-start prior (`f = [1/8, ..., 1/8]`). See `06_results_summary.md § Implementation Status` for the full list of simulation-vs-production differences.
