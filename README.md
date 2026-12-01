# Picktacular recommender

The learning engine behind **Picktacular**, a decision-support tool for operating-room pick lists at Cambridge Memorial Hospital. It finds supply items that are probably interchangeable, ranks them for clinicians to review, and gets sharper with every approve or reject.

This repo is the part I built: the feature set, the Linear Thompson Sampling recommender, and the simulations used to test it. The full app (FastAPI, React, SQLite) lives in my capstone team's repo.

**Write-ups:** [project page](https://agishan.github.io/projects/picktacular/) · [UWaterloo Health AI Lab](https://uwaterloo.ca/health-ai-analytics-lab/news/picktacular-adaptive-decision-support-operating-room) · [Cambridge Memorial Hospital](https://www.cmh.org/node/408) · Sustainable Design Award

## The problem

Two surgeons doing the same operation often pull different supplies. Some of those differences are habit: Brand A gauze versus Brand B gauze, doing the same job. Finding those swaps saves money and simplifies stock, but only about **2.2%** of candidate pairs are actually interchangeable. Reviewing pairs in random order wastes a clinician's time on the other 97.8%.

## How it works

1. **Score each candidate pair** on 8 features: description word overlap, gauge match, price ratio, mismatched and shared numbers in the descriptions (sizes, counts), a matching first word in the descriptions, total surgeons using the items, and how often the two items appear in the same surgery-and-surgeon context. I started from 23 candidate features and cut them with redundancy filtering and greedy forward selection. The selected set reaches an ensemble AUC of **0.92**.
2. **Rank with Linear Thompson Sampling.** Each supply category gets its own Bayesian linear model, warm-started from an equal-weight prior. The ranking samples from each model's posterior, so it explores while uncertain and exploits once it has evidence. I chose it over LinUCB because the exploration tunes itself.
3. **Learn from every decision.** Each approve or reject updates that category's posterior, so the next suggestions improve.
4. **Adaptive threshold.** Each category sets how much historical evidence it needs before showing a pair, based on how often clinicians have approved suggestions there.

## Results (simulation)

On 3,840 candidate pairs across 24 categories, top-5 suggestions were right **37.7%** of the time, against **5.3%** for the overlap-based ranking we started with: about **7× more precise**.

What the simulations also showed:

- **Most of that gain comes from the features, not the learning.** A static ranking that scores the same features with equal weights found more interchangeable pairs in the first 25 reviews than Thompson Sampling (29.1 vs 19.3 of 81). Thompson only pulls ahead in the largest category (sutures) after about 120 reviews, once it has enough feedback.
- **Less exploration worked better.** Sweeping the exploration parameter, the smallest values tested did best on this data (v = 0.005).
- **The labels came from an LLM (Claude), not clinicians.** The next step is validating against real expert decisions.

![Feature selection](figures/feature_information_analysis.png)

![Thompson vs static ranking](figures/learning_proof_cumulative_recall.png)

## Layout

```
recommender/
  lin_thompson.py     per-category Bayesian linear Thompson Sampling, persistence, ranking analytics
  features.py         the 8 pair features
simulation/
  run_simulation.py   compares ranking strategies under simulated expert review
  run_learning_proof.py   tests whether the model actually learns from feedback
  run_v_sweep.py      sweeps the exploration parameter
labeling/
  llm_labeling.py     LLM labelling of candidate pairs for ground truth
docs/                 algorithm overview, adaptive threshold, simulation write-ups
figures/              results plots
```

## Data

**No data is included.** The pick-list data belongs to the hospital, and the derived pair and label files are left out for the same reason. The simulation scripts expect `pairs_with_labels.csv`, `features.csv`, `co_occurrence_values.csv`, and `feature_validation.json` in a `results/` folder, so they show the method rather than run out of the box.

Built for the University of Waterloo Management Engineering capstone (2025–26) with my Picktacular team.
