# Implemented Enhancement: Lin Thompson Ranking + Percentile Filtering

> **Status: IMPLEMENTED.** This proposal has been fully implemented in the production system.
> See `backend/lin_thompson.py`, `backend/features.py`, and `backend/logic.py`.

## Problem Statement

The original swap recommendation system had two issues identified by simulation analysis (see `06_results_summary.md`):

1. **Ranking was effectively random.** The `exclusivity_score` (1 - Jaccard distance on surgeon sets) had 95.8% ties at exactly 1.0. Pairs were shown in essentially random order.
2. **Filtering used the wrong signal.** The adaptive threshold filtered on surgeon count (AUC=0.509), causing a death spiral that hid 88% of good pairs. Categories with low approval rates raised thresholds aggressively, hiding nearly everything.

## Proposed Two-System Architecture

Two complementary systems replace the current approach:

### System 1: Static Feature Score + Percentile Threshold (Filtering)

**What it does:** Decides *which pairs are visible*.

A static feature score is computed once at ingest time using 8 features — 7 selected by greedy forward selection (ensemble AUC=0.920 on the original 7) plus `co_occurrence`, a behavioural signal added during implementation:

| Feature | Description | Type |
|---------|-------------|------|
| `overlap_coeff` | Word overlap coefficient on item descriptions | Continuous [0,1] |
| `gauge_match` | Binary gauge number match (regex on descriptions) | Binary {0,1} |
| `price_ratio` | `min(price_a, price_b) / max(price_a, price_b)` | Continuous [0,1] |
| `number_mismatch` | Symmetric difference of numbers in descriptions (normalized, capped at 7) | Continuous [0,1] |
| `total_surgeons` | Combined surgeon count, normalized by dataset max | Continuous [0,1] |
| `shared_numbers` | Jaccard similarity on number sets from descriptions | Continuous [0,1] |
| `prefix_match` | First-word match on descriptions | Binary {0,1} |
| `co_occurrence` | Jaccard similarity on (surgery_id, surgeon_id) context pairs | Continuous [0,1] |

The `feature_score` is the equal-weighted average of all 8 features, normalized to [0,1].

> **Note:** The greedy forward selection (Notebook 02) validated 7 features at 0.92 AUC. The 8th feature (`co_occurrence`) was added based on domain reasoning — items that rarely co-occur on the same picklists are more likely to be substitutes. It was not part of the original feature selection process.

**User control:** A percentile slider (0-100%) lets the user choose how aggressively to filter. Setting it to 25% shows only the top 25% of pairs per category by feature score. Default is 100% (show all).

**Why this is better than adaptive thresholds:**
- Uses item description features (AUC=0.920) instead of surgeon count (AUC=0.509)
- Deterministic — doesn't create feedback loops
- User-controllable — experts choose their own threshold
- Per-category percentile ensures each category keeps its best pairs

### System 2: Linear Thompson Sampling (Ranking)

**What it does:** Decides *what order to show visible pairs*.

A per-category Bayesian linear regression model learns from expert approve/reject feedback which feature combinations predict interchangeability.

**How it works:**
1. Each category maintains a posterior over 8 feature weights: `B` matrix (8×8 precision), `f` vector (reward-weighted features)
2. When an expert approves/rejects a pair, the model updates: `B += x·xᵀ`, `f += reward·x`
3. To rank: sample `θ ~ N(μ, v²·B⁻¹)` where `μ = B⁻¹·f`, compute `score = X·θ` for all undecided pairs
4. Thompson sampling balances exploitation (showing pairs the model thinks are good) with exploration (maintaining uncertainty to discover new patterns)

**Simulation evidence:** Lin Thompson achieves P@30=11.3%, which is 5.2x better than the base rate (2.2%). At P@10, it reaches 27% precision — meaning ~3 of the first 10 pairs reviewed are genuinely interchangeable.

**Cold start:** The implementation uses a uniform prior (`B=I`, `f=[1/8, ..., 1/8]`) so that the initial `ranking_score` equals the static `feature_score` (equal-weighted average). This provides meaningful cold-start ordering rather than random exploration.

**Category-specific learning:** Each category learns different feature importance. Sutures might weight `gauge_match` highly while Electrosurgical might weight `price_ratio`. This is the key insight — the model discovers patterns that a static heuristic cannot.

## How They Work Together

```
Ingest → compute 8 features → compute feature_score (static, once)
                                    ↓
                        Percentile filter (user slider)
                                    ↓
                            Visible pairs
                                    ↓
                        Lin Thompson ranking (learned, updated per review)
                                    ↓
                            Ordered list shown to expert
                                    ↓
                        Expert approves/rejects
                                    ↓
                        Model updates → re-ranks category
```

## Analytics & Monitoring

The system tracks:
- **Ranking analytics:** Each review logs the pair's score, rank position, and model state
- **Learned weights:** API endpoint exposes what features matter most per category
- **Learning curves:** Rolling approval rate by model update count shows if the model improves
- **Precision@K:** Whether top-ranked pairs are approved more often than lower-ranked ones

## Backward Compatibility

- `exclusivity_score` and `category_thresholds` are preserved for display/stats
- Sort order falls back: `ranking_score → feature_score → exclusivity_score`
- Default `visibility_percentile=100` means no filtering change until the user adjusts the slider

## Implementation Differences from Proposal

| Aspect | Simulation | Implemented |
|--------|------------|-------------|
| Features | 7 (validated subset) | 8 (added `co_occurrence`) |
| Cold start prior | `f = 0` (random exploration) | `f = [1/8, ..., 1/8]` (starts at feature_score) |
| Model freeze | Frozen > continued (ablation result) | Continuous learning (no freeze) |
| Exploration param | `v = 1.0` | `v = 0.1` (10x less exploration) |

## References

- `02_feature_engineering.ipynb` — Feature selection and validation (AUC=0.920 on 7 features)
- `03_linucb_simulation.ipynb` — Algorithm comparison simulation
- `06_results_summary.md` — Full simulation results
- `backend/features.py` — Production 8-feature computation
- `backend/lin_thompson.py` — Production Lin Thompson model
