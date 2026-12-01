#!/usr/bin/env python3
"""
LLM Labeling Script for Swap Pair Interchangeability

Queries all algorithm-discovered swap pairs from the Picktacular database and
asks Claude to judge whether each pair of surgical supply items is
interchangeable. Results are saved to results/llm_labels.json, then merged
with pair metadata into results/pairs_with_labels.csv for downstream
simulation notebooks (02_feature_engineering, 03_linucb_simulation, etc.).

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python 01_llm_labeling.py [--db PATH] [--output PATH] [--batch-size N]

The companion notebook (notebooks/01_llm_labeling.ipynb) reads the output
for analysis and sanity checking — it does NOT call the API.
"""

import argparse
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from anthropic import Anthropic
except ImportError:
    sys.exit("anthropic SDK not installed. Run: pip install anthropic")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL = "claude-haiku-4-5-20251001"
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5
DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "backend" / "picktacular.db"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "llm_labels.json"
DEFAULT_CSV_OUTPUT = Path(__file__).resolve().parent / "results" / "pairs_with_labels.csv"

# ---------------------------------------------------------------------------
# System prompt — gives the LLM a clinical supply chain persona
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a senior perioperative supply chain analyst at a Canadian hospital with \
15 years of experience in operating room inventory management. You have deep \
knowledge of surgical instruments, consumables, suture materials, dressings, \
electrosurgical devices, and all other OR supply categories. You work closely \
with surgeons, nursing staff, and procurement teams to reduce pick-list \
variation and consolidate inventory without compromising patient safety.

Your task is to determine whether two surgical supply items within the same \
category are functionally interchangeable — meaning a surgeon could \
reasonably use either one for the same clinical purpose without affecting \
patient outcomes or surgical technique.

When evaluating, consider:
- **Function**: Do both items serve the same clinical purpose?
- **Size / Gauge / Dimensions**: Are size differences clinically significant? \
  (e.g., suture gauge 3-0 vs 4-0 are NOT interchangeable; same gauge with \
  different brand names likely ARE)
- **Material**: Are material differences clinically meaningful? \
  (e.g., absorbable vs non-absorbable sutures are NOT interchangeable; \
  two different brands of absorbable polyglactin sutures likely ARE)
- **Form factor**: Would the physical design difference affect surgical \
  technique? (e.g., pencil vs blade electrode are NOT interchangeable)
- **Price**: Price differences alone do NOT determine interchangeability, \
  but extreme price ratios (>10x) may indicate fundamentally different products.

Items that differ only by brand name, manufacturer, or minor packaging are \
interchangeable. Items that differ in gauge, size, material class, or \
fundamental function are NOT interchangeable.

Respond with ONLY a JSON object (no markdown, no explanation outside the JSON):
{
    "label": "interchangeable" or "not_interchangeable",
    "confidence": <float 0.0-1.0>,
    "reasoning": "<1-3 sentence explanation>"
}\
"""

# ---------------------------------------------------------------------------
# User prompt template
# ---------------------------------------------------------------------------

USER_PROMPT_TEMPLATE = """\
Category: {category}

Item A:
  Description: {descr_a}
  Price: ${price_a:.2f}
  Common Name: {common_name_a}

Item B:
  Description: {descr_b}
  Price: ${price_b:.2f}
  Common Name: {common_name_b}

Are these two items functionally interchangeable in a surgical setting?\
"""

# ---------------------------------------------------------------------------
# Database query
# ---------------------------------------------------------------------------

PAIRS_QUERY = """
SELECT
    s.id AS swap_id,
    s.item_a_id,
    s.item_b_id,
    s.category,
    s.surgeon_count_a,
    s.surgeon_count_b,
    s.shared_surgeon_count,
    s.exclusivity_score,
    ia.item_descr   AS descr_a,
    ia.price         AS price_a,
    ia.item_common_name AS common_name_a,
    ia.item_number   AS item_number_a,
    ia.item_key      AS item_key_a,
    ib.item_descr   AS descr_b,
    ib.price         AS price_b,
    ib.item_common_name AS common_name_b,
    ib.item_number   AS item_number_b,
    ib.item_key      AS item_key_b
FROM swaps s
JOIN items ia ON ia.id = s.item_a_id
JOIN items ib ON ib.id = s.item_b_id
WHERE s.is_user_added = 0
ORDER BY s.id
"""


def load_pairs(db_path: Path) -> list[dict]:
    """Load all algorithm-discovered swap pairs from the database."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(PAIRS_QUERY).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def label_pair(client: Anthropic, pair: dict) -> dict:
    """Call Claude to label a single swap pair. Returns label dict."""
    user_msg = USER_PROMPT_TEMPLATE.format(
        category=pair["category"],
        descr_a=pair["descr_a"] or "Unknown",
        price_a=pair["price_a"] or 0.0,
        common_name_a=pair["common_name_a"] or "N/A",
        descr_b=pair["descr_b"] or "Unknown",
        price_b=pair["price_b"] or 0.0,
        common_name_b=pair["common_name_b"] or "N/A",
    )

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=300,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            text = response.content[0].text.strip()
            result = json.loads(text)
            result["swap_id"] = pair["swap_id"]
            return result

        except json.JSONDecodeError:
            # LLM returned non-JSON; treat as failure
            if attempt == MAX_RETRIES:
                return {
                    "swap_id": pair["swap_id"],
                    "label": None,
                    "confidence": None,
                    "reasoning": f"FAILED after {MAX_RETRIES} retries: non-JSON response: {text[:200]}",
                    "_failed": True,
                }

        except Exception as e:
            if attempt == MAX_RETRIES:
                return {
                    "swap_id": pair["swap_id"],
                    "label": None,
                    "confidence": None,
                    "reasoning": f"FAILED after {MAX_RETRIES} retries: {str(e)[:200]}",
                    "_failed": True,
                }
            time.sleep(RETRY_DELAY_SECONDS * attempt)

    # Should not reach here, but just in case
    return {
        "swap_id": pair["swap_id"],
        "label": None,
        "confidence": None,
        "reasoning": "FAILED: unexpected exit from retry loop",
        "_failed": True,
    }


def merge_and_save_csv(pairs: list[dict], labels: list[dict], output_path: Path) -> None:
    """Merge pair metadata with LLM labels and save as CSV."""
    import pandas as pd

    pairs_df = pd.DataFrame(pairs)
    labels_df = pd.DataFrame(labels)[["swap_id", "label", "confidence", "reasoning"]]
    merged = pairs_df.merge(labels_df, on="swap_id", how="left")

    # Add binary column for simulation use
    merged["is_interchangeable"] = (merged["label"] == "interchangeable").astype(int)

    merged.to_csv(output_path, index=False)
    print(f"Saved {len(merged)} labeled pairs to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Label swap pairs with Claude")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to picktacular.db")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path")
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV_OUTPUT, help="Output CSV path")
    parser.add_argument("--batch-size", type=int, default=50, help="Save checkpoint every N pairs")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output file")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"Database not found: {args.db}")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("Set ANTHROPIC_API_KEY environment variable")

    client = Anthropic(api_key=api_key)
    pairs = load_pairs(args.db)
    print(f"Loaded {len(pairs)} swap pairs from {args.db}")

    # Resume support: skip already-labeled pairs
    existing_labels = []
    labeled_ids = set()
    if args.resume and args.output.exists():
        with open(args.output) as f:
            data = json.load(f)
        existing_labels = data.get("labels", [])
        labeled_ids = {l["swap_id"] for l in existing_labels if not l.get("_failed")}
        print(f"Resuming: {len(labeled_ids)} already labeled, skipping those")

    labels = list(existing_labels)
    errors = sum(1 for l in labels if l.get("_failed"))
    total = len(pairs)

    for i, pair in enumerate(pairs):
        if pair["swap_id"] in labeled_ids:
            continue

        result = label_pair(client, pair)
        labels.append(result)

        if result.get("_failed"):
            errors += 1

        done = len([l for l in labels if not l.get("_failed")])
        print(f"  [{done + errors}/{total}] swap_id={pair['swap_id']} -> {result.get('label', 'FAILED')}")

        # Checkpoint save
        if (i + 1) % args.batch_size == 0:
            _save_json(args.output, labels, total, errors)

    _save_json(args.output, labels, total, errors)
    print(f"\nDone. {len(labels) - errors}/{total} labeled, {errors} errors.")

    # Merge with pair metadata and save CSV
    successful_labels = [l for l in labels if not l.get("_failed")]
    if successful_labels:
        merge_and_save_csv(pairs, successful_labels, args.csv_output)


def _save_json(path: Path, labels: list[dict], total: int, errors: int) -> None:
    """Save labels JSON with metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "model": MODEL,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "total_pairs": total,
        "errors": errors,
        "labels": labels,
    }
    with open(path, "w") as f:
        json.dump(output, f, indent=2)


if __name__ == "__main__":
    main()
