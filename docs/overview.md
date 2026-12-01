# How the Swap-Suggestion Algorithm Works

## The Big Picture

The system looks at historical surgical data and asks one question: **"Which items in the same category are used by completely different surgeons?"** If Dr. Smith always picks Item A and Dr. Jones always picks Item B — but neither ever uses the other's — that's a strong hint that A and B do the same job. They're interchangeable, just a matter of personal preference.

Once the system finds these pairs, it scores them using engineered features, filters out weak suggestions, and presents them to clinical staff for review. Staff feedback (approve or reject) is fed back into a learning-to-rank model to make future suggestions better.

The full pipeline has five stages:

```
  Historical Data
       |
       v
  1. Find Candidate Pairs  (which items might be swappable?)
       |
       v
  2. Score Each Pair        (8 features + static feature_score + learned ranking_score)
       |
       v
  3. Filter by Percentile   (user-controlled feature_score threshold)
       |
       v
  4. Present to Experts     (ranked by Lin Thompson learned scores)
       |
       v
  5. Learn from Feedback    (update model, re-rank category)
       |
       +--------> loops back to step 3
```

---

## Stage 1: Finding Candidate Pairs

### What goes in

The system ingests historical pick-list data — spreadsheets that record which items were pulled for each surgery. Each row links a **surgery type**, an **operating surgeon**, and a **supply item** that belongs to a **category** (e.g., "Dressing", "Catheter", "Suction/Irrigation").

### How pairs are found

The algorithm groups items by surgery type and category, then compares every pair of items within the same group. For each pair, it builds two sets:

- **Surgeons who used Item A** (call this set $S_a$)
- **Surgeons who used Item B** (call this set $S_b$)

It then checks how much these two sets overlap. The less overlap, the more likely the items are substitutes. Pairs are admitted through three tiers:

| Overlap | Rule | Intuition |
|---|---|---|
| **No shared surgeons** | Admitted if enough total surgeons exist | Classic case: completely separate preference groups |
| **Exactly 1 shared surgeon** | Admitted if each side still has at least 1 exclusive surgeon | One surgeon uses both, but others are split — still a reasonable signal |
| **2+ shared surgeons** | Admitted, but score is heavily penalized | Weak signal — many surgeons use both, so probably not a pure preference split |

"Enough total surgeons" means the combined number of distinct surgeons across both items meets a minimum threshold (more on this in Stage 3).

### Analogy

Think of it like a restaurant menu. If Table 1 always orders the chicken and Table 2 always orders the fish, but nobody orders both, you might guess the chicken and fish fill the same "main course" role. The algorithm does this across every item pair in every category.

---

## Stage 2: Scoring Each Pair

Each admitted pair receives three scores, computed in layers:

### 2a. Exclusivity Score (legacy, computed at ingest)

The original **exclusivity score** measures how separated the two surgeon groups are using the Jaccard distance:

$$\text{exclusivity}(a, b) = 1 - \frac{|\text{surgeons who used both}|}{|\text{all surgeons who used either}|}$$

If two or more surgeons use both items, the score is capped at **0.1**. This score is preserved for backward compatibility but carries weak signal — 95.8% of pairs score exactly 1.0.

### 2b. Feature Score (static, computed at ingest)

Eight engineered features are computed for each pair:

| Feature | Description |
|---------|-------------|
| `overlap_coeff` | Word overlap coefficient on item descriptions |
| `gauge_match` | Binary gauge number match |
| `price_ratio` | `min(price_a, price_b) / max(price_a, price_b)` |
| `number_mismatch` | Symmetric difference of numbers in descriptions (normalized) |
| `total_surgeons` | Combined surgeon count, normalized by dataset max |
| `shared_numbers` | Jaccard on number sets from descriptions |
| `prefix_match` | First-word match on descriptions |
| `co_occurrence` | Jaccard on (surgery_id, surgeon_id) context pairs |

The `feature_score` is the equal-weighted average of all 8 features, normalized to [0,1]. It is computed once at ingest and used for percentile-based filtering (Stage 3).

### 2c. Ranking Score (learned, updated per feedback)

A **Linear Thompson Sampling** model learns per-category feature weights from expert feedback. After each approve/reject, the model updates and re-scores all undecided pairs in that category. The `ranking_score` is the primary sort key for presenting alternatives to experts. See Stage 5 for details.

---

## Stage 3: Filtering by Percentile

Not every candidate pair gets shown. The system uses a **percentile-based filter** on `feature_score` to control which pairs are visible, with a user-adjustable slider.

### How it works

For each supply category, pairs are ranked by their static `feature_score`. The user sets a `visibility_percentile` (0-100%, default 100%). Only pairs in the top N% of feature scores within their category are shown. Setting it to 25% shows only the top quarter of pairs per category.

### Why percentile filtering

The system's 8 features (ensemble AUC=0.92 on 7 validated features) carry far stronger signal than surgeon count alone. Percentile filtering:
- Uses the best available signal (`feature_score`) rather than a weak proxy (surgeon count)
- Is deterministic — no feedback loops
- Is user-controllable — experts choose their own quality threshold
- Applies per-category, ensuring each category retains its best candidates

### Legacy: Adaptive Surgeon-Count Threshold

The system also computes a per-category **adaptive threshold** on surgeon count: `τ = round(2 + (1 - approval_rate) × 4)`, range [2, 6]. This was the original filtering mechanism (see `algorithm/adaptive-threshold.md` for details). It is still computed and displayed in the UI for category-level feedback stats, but **no longer controls visibility**. The `apply_threshold_visibility()` function delegates to `apply_percentile_visibility()`.

### Analogy

Think of the percentile filter as a quality bar. The `feature_score` measures how likely a pair is to be a good swap based on description similarity, price proximity, gauge matching, and usage patterns. The slider lets experts say "only show me the top 25% of candidates" — filtering out noise while keeping the best suggestions in every category.

---

## Stage 4: Presenting to Experts

When a clinician views an item in the interface, the system retrieves all visible swap candidates for that item and ranks them using a three-tier sort: `ranking_score → feature_score → exclusivity_score`. The Lin Thompson learned score takes priority when available; pairs without a learned score fall back to their static feature score, then to the legacy exclusivity score.

Each suggestion displays:

- The alternative item's name and category
- The exclusivity score, feature score, and ranking score
- How many surgeons used each item and how many used both
- The price difference between the two items
- Usage frequency across the hospital
- The **last actor** (who most recently approved or added the pair) and their **justification comment**, providing an audit trail directly in the suggestion view
- **Category-level feedback stats**: the current effective threshold for the pair's category, along with the category's approved count, rejected count, and overall approval rate — giving clinicians context on how well the algorithm is performing in that supply category

**Price and usage are shown for context but do not influence the ranking or which pairs are surfaced.** Ranking is driven by learned feature weights (Lin Thompson) and static feature scores.

Manually added pairs (suggested by a human, not discovered by the algorithm) appear below algorithm-discovered ones since they have no computed score.

Items that a specific surgeon has been excluded from (see per-surgeon exclusions below) are filtered out of that surgeon's swap suggestions.

---

## Stage 5: Learning from Feedback

Every time a clinician interacts with a suggestion, their decision feeds back into the system.

### Available actions

| Action | Effect |
|---|---|
| **Approve** | Marks the pair as a confirmed swap. It stays visible and counts toward the category's approval rate. |
| **Reject** | Marks the pair as not interchangeable. It is hidden from suggestions and counts toward the category's rejection rate. |
| **Add** | A clinician manually proposes a swap pair that the algorithm didn't find. |
| **Unapprove** | Retracts a previous approval without fully reverting it. The pair returns to an unevaluated state and becomes subject to threshold filtering again — it may be hidden if the category threshold has risen since the original approval. |
| **Revert** | Undoes a specific historical action, restoring the pair to its previous state (see details below). |

### Scope: global, surgery-specific, and per-surgeon

Each action can apply at three levels:

- **Global**: Affects the pair across all surgery types (e.g., "these two dressings are always interchangeable").
- **Surgery-specific**: Affects the pair only for a particular surgery (e.g., "these two dressings are interchangeable for knee replacements, but not for cardiac procedures").
- **Per-surgeon exclusion**: Removes a specific item from swap suggestions for a single surgeon only. This is stored separately from the swap pair itself — it does not affect the pair's approval/rejection status or category threshold, but it filters the item out of that surgeon's view. Useful when a particular surgeon has a strong preference or clinical reason to avoid an item, without blocking it for everyone else.

A global rejection suppresses the pair everywhere. A surgery-specific rejection only suppresses it for that surgery. A per-surgeon exclusion only affects that one surgeon's suggestions.

### How revert works

Revert operates on individual historical events in the audit trail, not on the pair as a whole. Each action (approve, reject, add, unapprove) is logged as an event, and any event can be reverted individually. The system handles each type differently:

| Reverted action | What happens |
|---|---|
| **Added** | Clears the manual flag. If the pair has no algorithm score, no approval, and no rejection, the row is auto-deleted (cleanup of pure manual entries). |
| **Removed / Excluded** | Re-adds the item as a manual swap, or re-creates the per-surgeon exclusion if it was surgeon-scoped. |
| **Approved** | Clears the approval, returning the pair to an unevaluated state. |
| **Unapproved** | Restores the approval. |
| **Rejected** | Clears the rejection, returning the pair to an unevaluated state. |

An event that has already been reverted cannot be reverted again (no double-reverts). A revert action itself cannot be reverted. Every revert requires an actor name and justification comment for the audit trail.

### Concurrency control

Because multiple clinicians may review swaps at the same time, the system uses **optimistic concurrency control** to prevent conflicting edits. Every swap row carries an `updated_at` timestamp. When a clinician takes an action, the system checks that the swap hasn't been modified since the clinician last loaded it. If another user changed the swap in the meantime, the action is rejected with a conflict error and the clinician is prompted to refresh before retrying. This prevents scenarios like two users simultaneously approving and rejecting the same pair.

### The feedback loop

After every expert action, three things happen immediately:

1. **Lin Thompson model updates** — the per-category Bayesian linear model updates its posterior using the reviewed pair's 8-feature vector and the feedback (approve=1, reject=0). It then re-scores all undecided pairs in that category, updating their `ranking_score`. This means every feedback event immediately reshuffles the ranking of remaining alternatives.
2. **Thresholds are recalculated** for the affected category using the updated approval/rejection counts (computed for display/stats).
3. **A visibility pass runs** across all unevaluated pairs in that category using the percentile filter:
   - Pairs below the user's chosen feature_score percentile are hidden.
   - Pairs above the percentile are restored.
   - Rejected pairs are also excluded from the swap index entirely — they are not just hidden but actively filtered out of candidate lists.

### How Lin Thompson learns

The model maintains a Bayesian linear regression posterior per category:
- **B matrix** (8×8 precision): `B += x·xᵀ` after each observation
- **f vector** (reward-weighted features): `f += reward·x`
- **Scoring**: sample `θ ~ N(μ, v²·B⁻¹)` where `μ = B⁻¹·f`, score = `X·θ`

The Thompson sampling approach naturally balances exploitation (ranking by learned weights) with exploration (sampling from the posterior to discover new patterns). The exploration parameter `v = 0.1` controls the width of sampling.

Over time, categories where gauge matching predicts interchangeability will learn high weights for `gauge_match`, while categories where price similarity matters will learn high weights for `price_ratio`. Each category discovers its own feature importance.

### Analogy

It's like a feedback loop in a recommendation system. If you keep hitting "thumbs up" on movie recommendations in the comedy genre, the system learns what you like about comedies and ranks those features higher. If you keep hitting "thumbs down," it adjusts which features matter and resurfaces different candidates. Every time you give feedback, it immediately re-ranks everything.

---

## Analytics: Measuring Impact

The system includes an analytics layer that measures the real-world impact of swap decisions and picklist optimization. Analytics do not influence the algorithm's scoring or threshold logic — they are a reporting layer built on top of the swap and picklist data.

### Annualized cost projections

Raw cost totals from picklist data can be misleading because different surgeon-procedure combinations vary widely in case volume. When surgical case volume data is available (uploaded separately from picklist data), the system weights costs by actual case counts per surgeon-procedure pair to produce annualized projections. When case volume data is not available, the system falls back to raw (unadjusted) figures and flags them as such.

### What the analytics track

- **Annualized spend**: Total projected annual cost across all surgeon-procedure pairs, weighted by case volume.
- **Approved swap savings**: The potential annual savings from all confirmed (approved) swap pairs, based on price differences and case volumes.
- **Builder savings**: The cost reduction achieved through custom picklists — the difference between original and modified picklist costs, annualized.
- **Average items per picklist**: A consolidation metric showing how much picklists have been streamlined.
- **Progress tracking**: The cost delta between the first uploaded version and the latest, showing cumulative impact over time.

### Wins and opportunities

The system identifies two ranked lists:

- **Wins**: The top procedures by cost reduction from their first picklist version to their latest — showing where the most savings have already been achieved.
- **Opportunities**: The top procedures by remaining potential savings from approved swaps that haven't yet been implemented in picklists — showing where the biggest gains are still available.

Both are weighted by case volume when available and limited to the top entries for dashboard display.

### Surgeon-level filtering

Analytics can be filtered to a specific surgeon, allowing administrators to examine cost trends and optimization impact for individual surgeons rather than only at the aggregate level. This applies to upload trends (cost over time per procedure), so the impact of picklist changes can be attributed to specific surgeon-procedure combinations.

### Category cost history

The system tracks category-level cost trends across all uploaded picklist versions, showing how spending in each supply category has evolved over time. This allows clinicians and administrators to see the trajectory of spending in categories like "Dressing" or "Catheter" and identify where optimization efforts are having the most impact.

### Upload audit trail

Every data upload (picklists, inventory, surgical case data) records who performed the upload and their justification for doing so. This provides a complete audit trail of data changes that feed into the algorithm, making it possible to trace any shift in swap suggestions back to the specific data upload that caused it.

---

## What the Algorithm Does NOT Do

Understanding the boundaries is just as important as understanding the mechanism:

- **It does not use item metadata for candidate discovery.** Price, manufacturer, and material play no role in which pairs are admitted as candidates. However, item descriptions, prices, and usage patterns are used for **scoring and ranking** via the 8-feature vector.
- **It does not automatically resurface rejected pairs.** Once a pair is rejected, only a deliberate human revert action can bring it back. The system will never re-propose it on its own.
- **Learning adapts per category, not per item.** The Lin Thompson model and the legacy threshold both operate at the category level. A few bad suggestions in the "Catheter" category affect learned weights for all catheter pairs. (Per-surgeon exclusions operate at the individual item level, but they are manual overrides — they do not feed into model updates or threshold calculations.)
- **It does not weight recent feedback more heavily.** A rejection from six months ago carries the same influence as one from today.
- **It does not account for feedback volume beyond the minimum.** A category with 3 decisions and a category with 300 decisions at the same approval rate will have the same threshold.

---

## Summary

The algorithm is a **human-in-the-loop system** that mines surgeon usage patterns to find items that are likely interchangeable, scores them using 8 engineered features and a per-category Bayesian linear model, filters them through a user-controlled percentile threshold, and continuously refines its ranking based on expert feedback via Linear Thompson Sampling. It supports feedback at three levels of granularity — global, surgery-specific, and per-surgeon — allowing the system to respect both broad institutional decisions and individual surgeon preferences. An analytics layer measures the real-world cost impact of swap decisions and picklist optimization, weighted by actual surgical case volumes. The system uses interpretable linear models with exposed feature weights, maintaining auditability in a clinical setting where transparency matters.
