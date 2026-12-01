# Algorithm Code ↔ Math Validation

This document verifies that the code in `backend/lin_thompson.py` and
`backend/features.py` accurately implements the mathematics described on the
poster and in project documentation.

---

## 1. Feature Vector  x ∈ ℝ⁸

**Math:**

$$
\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_8 \end{bmatrix}
\quad \text{where each } x_i \in [0, 1]
$$

**Code** (`features.py:56–126`):

```python
def compute_features(
    descr_a, descr_b, price_a, price_b,
    surgeon_count_a, surgeon_count_b, max_total_surgeons,
    co_occurrence=0.0,
) -> Tuple[float, ...]:
    ...
    return (
        overlap_coeff,     # x₁  word overlap coefficient
        gauge_match,       # x₂  binary gauge number match
        price_ratio,       # x₃  min(pₐ,p_b)/max(pₐ,p_b)
        number_mismatch,   # x₄  1 − sym_diff/7
        total_surgeons,    # x₅  (countₐ + count_b) / max
        shared_numbers,    # x₆  Jaccard on number sets
        prefix_match,      # x₇  binary first-word match
        co_occurrence,     # x₈  Jaccard on context sets
    )
```

**Verified:** All 8 features are returned as a tuple in `FEATURE_NAMES` order,
all clamped to [0, 1].

---

## 2. Static Feature Score

**Math:**

$$
\text{feature\_score} = \frac{1}{8} \sum_{i=1}^{8} x_i
$$

**Code** (`features.py:129–131`):

```python
def compute_feature_score(features: Tuple[float, ...]) -> float:
    """Equal-weighted average of all features, normalized to [0, 1]."""
    return sum(features) / len(features) if features else 0.0
```

**Verified:** `len(features) == 8`, so this is exactly `(1/8) Σ xᵢ`.

---

## 3. Bayesian Linear Model — Prior (Cold Start)

**Math:**

$$
\mathbf{B}_0 = \mathbf{I}_8, \qquad
\mathbf{f}_0 = \frac{1}{8} \cdot \mathbf{1}_8
$$

The cold-start prior places equal weight on each feature so that
`ranking_score = xᵀ(B₀⁻¹ f₀) = xᵀ · (1/8) · 1 = feature_score`.

**Code** (`lin_thompson.py:33–45`):

```python
class LinThompsonModel:
    def __init__(self, b_matrix=None, f_vector=None, n_updates=0, v_param=0.1):
        self.B = b_matrix if b_matrix is not None else np.eye(N_FEATURES)
        self.f = f_vector if f_vector is not None else np.full(N_FEATURES, 1.0 / N_FEATURES)
        self.n_updates = n_updates
        self.v = v_param
```

**Verified:**
- `np.eye(N_FEATURES)` → I₈
- `np.full(N_FEATURES, 1.0 / N_FEATURES)` → (1/8, 1/8, …, 1/8)ᵀ
- Posterior mean μ₀ = B₀⁻¹ f₀ = I⁻¹ · (1/8)·1 = (1/8)·1
- Therefore `xᵀμ₀ = (1/8) Σ xᵢ = feature_score` ✓

---

## 4. Posterior Mean μ

**Math:**

$$
\boldsymbol{\mu} = \mathbf{B}^{-1} \mathbf{f}
$$

**Code** (`lin_thompson.py:47–53`):

```python
@property
def B_inv(self) -> np.ndarray:
    return np.linalg.inv(self.B)

@property
def mu(self) -> np.ndarray:
    return self.B_inv @ self.f
```

**Verified:** `B_inv @ f` is matrix–vector multiplication `B⁻¹f` = μ.

---

## 5. Thompson Sampling — Score Computation

**Math:**

$$
\boldsymbol{\theta} \sim \mathcal{N}\!\left(\boldsymbol{\mu},\; v^2 \mathbf{B}^{-1}\right),
\qquad
\text{scores} = \mathbf{X}\boldsymbol{\theta}
$$

where X is the (n × 8) matrix of feature vectors for all undecided pairs.

**Code** (`lin_thompson.py:61–69`):

```python
def score_batch(self, X: np.ndarray) -> np.ndarray:
    """Sample theta from posterior and compute scores for all rows in X."""
    B_inv = self.B_inv
    mu = B_inv @ self.f
    try:
        theta = np.random.multivariate_normal(mu, self.v**2 * B_inv)
    except np.linalg.LinAlgError:
        theta = mu    # fallback: use posterior mean (greedy)
    return X @ theta
```

**Verified:**
- Mean of the normal: `mu` = B⁻¹f ✓
- Covariance: `self.v**2 * B_inv` = v² B⁻¹ ✓
- Scores: `X @ theta` = Xθ ✓
- Fallback to μ on numerical issues is safe (equivalent to greedy/exploit-only)

---

## 6. Bayesian Online Update

**Math:**

On observing feature vector **x** with reward r ∈ {0, 1}:

$$
\mathbf{B} \leftarrow \mathbf{B} + \mathbf{x}\mathbf{x}^\top
$$
$$
\mathbf{f} \leftarrow \mathbf{f} + r \cdot \mathbf{x}
$$

**Code** (`lin_thompson.py:55–59`):

```python
def update(self, x: np.ndarray, reward: float) -> None:
    """Update posterior with a single observation."""
    self.B += np.outer(x, x)
    self.f += reward * x
    self.n_updates += 1
```

**Verified:**
- `np.outer(x, x)` computes xxᵀ ✓
- `reward * x` computes r·x ✓
- These are the standard rank-1 Bayesian linear regression updates
  (Sherman–Morrison form of the posterior for Gaussian likelihood with
  known noise variance)

---

## 7. Full Update-and-Rerank Pipeline

**Math (per category c):**

1. Load model (Bₓ, fₓ) for category c
2. Get feature vector x for the reviewed pair
3. Update: B ← B + xxᵀ, f ← f + r·x
4. Save model
5. For every undecided pair i in category c:
   - Sample θ ~ 𝒩(B⁻¹f, v²B⁻¹)
   - Set ranking_scoreᵢ = xᵢᵀθ
6. Persist new ranking scores

**Code** (`lin_thompson.py:131–187`):

```python
def update_and_rerank(conn, category, swap_id, reward):
    # Step 1: get feature vector for reviewed pair
    x = np.array([feat_row[f"feat_{name}"] or 0.0 for name in FEATURE_NAMES])

    # Step 2: load, update, save model
    model = load_model(conn, category)
    model.update(x, reward)          # B += xxᵀ, f += r·x
    save_model(conn, category, model)

    # Step 3: build feature matrix for all undecided pairs
    X = np.array([
        [row[f"feat_{name}"] or 0.0 for name in FEATURE_NAMES]
        for row in undecided
    ])

    # Step 4: sample θ and re-score
    scores = model.score_batch(X)    # θ ~ N(μ, v²B⁻¹); scores = Xθ

    # Step 5: persist
    for swap_db_id, score in zip(ids, scores):
        conn.execute(
            "UPDATE swaps SET ranking_score = ? WHERE id = ?",
            (float(score), swap_db_id),
        )
```

**Verified:** Each step maps 1-to-1 with the mathematical description.

---

## 8. Exploration Parameter v

**Math:**

The covariance of the posterior sample is scaled by v²:

$$
\text{Cov}(\boldsymbol{\theta}) = v^2 \mathbf{B}^{-1}
$$

- Larger v → wider sampling → more exploration (diverse rankings)
- Smaller v → tighter sampling → more exploitation (greedy by posterior mean)

**Code** (`lin_thompson.py:45`):

```python
self.v = v_param   # default 0.1
```

Used in `score_batch`:
```python
theta = np.random.multivariate_normal(mu, self.v**2 * B_inv)
```

**Verified:** v = 0.1 means the standard deviation of θ samples is 0.1 × √diag(B⁻¹).
This is conservative — prioritizes exploitation while still permitting exploration
in high-uncertainty directions.

---

## 9. Model Confidence

**Math:**

$$
\text{confidence} = \text{clamp}\!\left(1 - \overline{\text{diag}(\mathbf{B}^{-1})},\; 0,\; 1\right)
$$

As feedback accumulates, B grows (more certainty), B⁻¹ shrinks → confidence → 1.

**Code** (`lin_thompson.py:76–80`):

```python
def get_confidence(self) -> float:
    B_inv = self.B_inv
    mean_var = np.mean(np.diag(B_inv))
    return float(max(0.0, min(1.0, 1.0 - mean_var)))
```

**Verified:** `np.diag(B_inv)` extracts diagonal variances; mean is averaged;
`1 - mean_var` gives confidence; clamped to [0, 1].

---

## 10. Reward Mapping

| Clinician Action | Reward (r) | Effect on f |
|---|---|---|
| Approve | 1.0 | f ← f + x (feature vector reinforced) |
| Reject | 0.0 | f unchanged (only B updated via xxᵀ) |

**Code** — called from `logic.py`:

```python
# approve_swap (logic.py)
update_and_rerank(conn, category, swap_id, reward=1.0)

# reject_swap (logic.py)
update_and_rerank(conn, category, swap_id, reward=0.0)
```

**Verified:** Approve reinforces the feature pattern; reject only tightens
the precision matrix (adds certainty without reward), which naturally
down-weights similar feature patterns in future scoring.

---

## Summary

| Poster Claim | Math | Code Location | Match |
|---|---|---|---|
| 8 engineered features | x ∈ ℝ⁸, all in [0,1] | `features.py:56–126` | ✓ |
| Static feature score | (1/8) Σ xᵢ | `features.py:129–131` | ✓ |
| Cold-start prior | B₀=I, f₀=(1/8)·1 | `lin_thompson.py:40–43` | ✓ |
| Posterior mean | μ = B⁻¹f | `lin_thompson.py:52–53` | ✓ |
| Thompson sampling | θ ~ 𝒩(μ, v²B⁻¹) | `lin_thompson.py:66` | ✓ |
| Ranking score | xᵀθ | `lin_thompson.py:69` | ✓ |
| Bayesian update (B) | B ← B + xxᵀ | `lin_thompson.py:57` | ✓ |
| Bayesian update (f) | f ← f + r·x | `lin_thompson.py:58` | ✓ |
| Exploration param | v = 0.1 | `lin_thompson.py:45` | ✓ |
| Per-category models | One (B, f) per category | `lin_thompson.py:102–110` | ✓ |
| Online re-ranking | Re-score all undecided after each decision | `lin_thompson.py:163–187` | ✓ |
