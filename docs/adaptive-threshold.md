# Adaptive Category Threshold Mechanism

> **Status: LEGACY.** This mechanism is still computed for display/stats but **no longer controls
> visibility**. The production system uses **percentile-based filtering** on `feature_score`
> (see `overview.md § Stage 3`). The `apply_threshold_visibility()` function now delegates to
> `apply_percentile_visibility()`. This document is preserved for historical context and because
> the threshold values are still shown in the UI.

## Purpose

The adaptive threshold was designed to control how much historical evidence the system requires before surfacing a swap candidate to clinicians. It operates at the **category level** — each supply category (e.g., "Dressing", "Suction/Irrigation", "Staplers & Staples") maintains its own independent threshold. The mechanism was created to solve a fundamental tension: the system must be permissive enough to surface useful suggestions early, but conservative enough to avoid flooding clinicians with low-quality candidates that erode trust.

## Why It Was Replaced

Simulation analysis (see `simulations/analysis/07_proposed_enhancement.md`) found that surgeon count is a weak predictor of interchangeability (AUC=0.509), while the 8-feature `feature_score` is much stronger (ensemble AUC=0.920 on 7 validated features). Filtering on surgeon count caused a death spiral: categories with low approval rates raised thresholds aggressively, hiding nearly everything including good pairs. The percentile-based system filters on the stronger signal and gives users direct control via a slider.

## Definition

For a given category $c$, let:

| Symbol | Definition |
|---|---|
| $n_{\text{approved}}^c$ | Number of swap pairs in category $c$ that experts have approved |
| $n_{\text{rejected}}^c$ | Number of swap pairs in category $c$ that experts have rejected |
| $n_{\text{total}}^c$ | $n_{\text{approved}}^c + n_{\text{rejected}}^c$ |
| $r_c$ | Approval rate: $n_{\text{approved}}^c / n_{\text{total}}^c$ |
| $\tau_{\text{base}}$ | Minimum threshold (fixed at 2) |
| $\tau_{\text{max}}$ | Maximum threshold (fixed at 6) |
| $n_{\text{min}}$ | Minimum feedback count before adaptation begins (fixed at 3) |

The effective threshold $\tau_c$ is:

$$\tau_c = \begin{cases} \tau_{\text{base}} & \text{if } n_{\text{total}}^c < n_{\text{min}} \\[6pt] \text{round}\!\left(\tau_{\text{base}} + (1 - r_c) \cdot (\tau_{\text{max}} - \tau_{\text{base}})\right) & \text{otherwise} \end{cases}$$

Clamped to the range $[\tau_{\text{base}},\ \tau_{\text{max}}] = [2, 6]$.

## What the Threshold Controls

A swap candidate pair $(a, b)$ is only surfaced if the **union surgeon count** — the total number of distinct surgeons who have used either item — meets or exceeds the category threshold:

$$|S_a \cup S_b| \geq \tau_c$$

A higher threshold demands more historical surgeon evidence before the system considers the pair credible enough to show. In concrete terms:

- $\tau_c = 2$: A pair is surfaced as soon as two distinct surgeons have used the items (one each). This is the most permissive setting.
- $\tau_c = 6$: At least six distinct surgeons must appear across the two items' usage histories before the pair is shown. This is the most conservative setting.

## How It Adapts

The threshold responds to the **cumulative approval rate** within each category. The adaptation is a linear interpolation between the base and maximum thresholds, driven by the rejection proportion:

$$\tau_c = \tau_{\text{base}} + (1 - r_c) \cdot (\tau_{\text{max}} - \tau_{\text{base}})$$

This produces the following behaviour:

| Approval Rate ($r_c$) | Effective Threshold ($\tau_c$) | Interpretation |
|---|---|---|
| 100% | 2 | Every suggestion accepted — stay permissive |
| 75% | 3 | Mostly good — slight tightening |
| 50% | 4 | Mixed feedback — moderate evidence required |
| 25% | 5 | Mostly rejected — demand strong evidence |
| 0% | 6 | All rejected — maximum conservatism |

### Cold Start

When a category has fewer than 3 total expert decisions ($n_{\text{total}}^c < 3$), the threshold remains at $\tau_{\text{base}} = 2$. This prevents a single early rejection from over-constraining the system before a meaningful signal has accumulated.

### Worked Example

Consider the "Dressing" category after the following expert feedback:

- 8 swap pairs approved
- 2 swap pairs rejected
- $n_{\text{total}}^c = 10$, which exceeds $n_{\text{min}} = 3$

$$r_c = \frac{8}{10} = 0.8$$

$$\tau_c = \text{round}(2 + (1 - 0.8) \times (6 - 2)) = \text{round}(2 + 0.8) = \text{round}(2.8) = 3$$

The system requires at least 3 distinct surgeons across a pair's usage history before surfacing it in the Dressing category. If two more rejections arrive (dropping $r_c$ to $6/12 = 0.5$), the threshold rises to 4.

## Recomputation and Visibility Pass

The threshold is not a static parameter — it is recomputed **after every expert action** (approve, reject, add, unapprove, or revert). Immediately following recomputation, a visibility pass runs across all unevaluated algorithmic swap pairs in the database:

1. **Hide**: Pairs where $|S_a \cup S_b| < \tau_c$ and that have not been manually approved, rejected, or added are marked hidden.
2. **Restore**: Previously hidden pairs where $|S_a \cup S_b| \geq \tau_c$ are restored to visibility.
3. **Exclude rejected**: Rejected pairs are filtered out of the swap candidate index entirely — they are not merely hidden by threshold but actively excluded from all candidate lists, regardless of their surgeon count.

This means the candidate pool is not fixed at ingestion time. A single approval in a conservative category can lower the threshold enough to surface previously hidden pairs, while a rejection can raise it enough to hide borderline ones. Expert actions in one part of a category ripple outward to affect which candidates are visible across that entire category.

All swap mutations are protected by **optimistic concurrency control**: each swap row carries an `updated_at` timestamp, and any action that would modify the row first verifies that no other user has changed it since the acting user last loaded the data. This prevents conflicting edits when multiple clinicians review swaps simultaneously.

## Limitations

- **Category-level granularity**: The threshold applies uniformly to all items within a category. A category with a high baseline rejection rate (e.g., due to a few genuinely poor candidates) penalizes all pairs in that category equally, including potentially strong ones. There is no item-level or sub-category adaptation. (Note: per-surgeon item exclusions exist as a separate mechanism but operate outside the threshold system — they filter individual items from a specific surgeon's view without affecting category-level approval rates or thresholds.)
- **Linear model**: The relationship between approval rate and threshold is a simple linear interpolation. It does not account for feedback recency, feedback volume beyond the minimum, or the distinction between weak rejections and strong ones.
- **No decay**: Historical feedback is weighted equally regardless of age. Early decisions made with limited data carry the same influence as recent decisions, even as the underlying item catalogue evolves.

## ELI10

Imagine you work at a hospital and you notice that Dr. Smith always uses Brand A gauze and Dr. Jones always uses Brand B gauze, but they never use each other's. That's a clue that those two gauzes probably do the same job — they're just a matter of personal preference. The system looks for exactly this pattern across thousands of items and hundreds of surgeons.

But before it shows a suggestion to anyone, it asks: "Do I have enough evidence?" That's what the threshold is. It's basically a trust dial for each category of supplies.

- The dial starts low (2 surgeons is enough evidence).
- Every time a nurse or manager looks at a suggestion and says "yes, good swap," the dial stays low — the system is doing a good job in that category.
- Every time someone says "no, bad swap," the dial turns up — now the system needs more surgeons to agree before it'll suggest something in that category again.

So if the system keeps getting it right for Dressings, it stays confident and keeps showing suggestions early. But if it keeps getting it wrong for Catheters, it becomes more cautious and waits until it has stronger evidence before suggesting anything there.

The dial resets its position every time someone gives feedback, and it immediately hides or reveals suggestions based on the new setting. Think of it like a teacher who gives harder tests to the class that keeps failing — not to punish them, but to make sure the answers are really solid before presenting them.
