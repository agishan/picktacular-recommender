# Notebook 3: LinUCB Simulation

> **Note:** This notebook used an unrealistic global-pool protocol. Its results (`linucb_results.json`)
> are superseded by Notebook 4 Part III (`proving_learning_results.json`), which uses the realistic
> item-by-item protocol matching the production UI.

## Purpose

Simulate a LinUCB (Linear Upper Confidence Bound) contextual bandit to test whether adaptive ranking improves swap pair recommendations over the current static Jaccard-based system.

## Prerequisites

Requires outputs from Notebooks 1-2:
- `pairs_with_labels.csv` — 3,840 swap pairs with LLM interchangeability labels
- `features.csv` — 27 engineered features per pair (text similarity, price, domain-specific, usage, identifiers)
- `feature_validation.json` — Optimal 7-feature subset from greedy forward selection (0.92 ensemble AUC)

## How It Works

### LinUCB Algorithm

LinUCB maintains a **per-category** linear model that learns which feature patterns predict interchangeability. For each unreviewed pair, it computes:

```
score = x'*theta + alpha * sqrt(x'*A_inv*x)
```

- `x'*theta` — **exploitation**: predicted reward based on learned weights
- `alpha * sqrt(x'*A_inv*x)` — **exploration**: uncertainty bonus for under-explored feature regions

After each expert review (approve/reject), the model updates its weight matrix using the pair's features and the observed reward. The key property: LinUCB learns **per category**, so feedback in "Sutures" doesn't affect scoring in "Dressings".

### Baselines Compared

| Method | Learning? | Description |
|--------|-----------|-------------|
| **Current System** | No | Sort by `exclusivity_score` descending (what the app does today) |
| **Random** | No | Shuffled order (equivalent to current system within the 1.0 tier since 95.8% of pairs score identically) |
| **Static Heuristic** | No | Equal-weighted sum of all selected features |
| **LinUCB (alpha=0.5/1.0/2.0)** | Yes | Adaptive ranking with per-category learning; alpha controls exploration vs exploitation |

### Simulation Protocol

1. All 3,840 pairs start unreviewed
2. Each step: rank all unreviewed pairs, select the highest-scored one
3. Reveal the LLM label (interchangeable or not) as the "expert decision"
4. Update the model (LinUCB only; baselines are static)
5. Repeat until all pairs reviewed
6. Run 10 trials with different random seeds for statistical stability

## Metrics

- **Precision@K** — fraction of interchangeable pairs in the first K reviews (K = 10, 30, 50, 100, 200)
- **Rolling Precision** — sliding-window precision to visualize learning over time (window=50)
- **Cumulative Regret** — total rejected suggestions; lower is better
- **Learning Signal** — second-half precision minus first-half precision; positive means the algorithm is improving
- **Learned Feature Weights** — which features LinUCB discovered as most predictive, per category

## Outputs

| File | Description |
|------|-------------|
| `linucb_results.json` | Full simulation results: precision@K, learning signal, learned weights |
| `linucb_results.png` | 4-panel comparison chart (rolling precision, cumulative regret, P@K bars, feature weights) |

## Key Results to Look For

1. **Does LinUCB beat the current system on P@30?** If yes, feature-based learning adds value beyond Jaccard alone.
2. **Is the learning signal positive?** Positive = second half of reviews are more precise than the first half, confirming the model adapts.
3. **Which alpha performs best?** Lower alpha = more exploitation (greedy); higher alpha = more exploration (tries uncertain pairs). The best alpha balances the tradeoff for this dataset size.
4. **What features did LinUCB learn to weight highest?** These reveal which item attributes (price similarity, description overlap, gauge match, etc.) are most predictive of real interchangeability — insight that could inform the static scoring system too.
