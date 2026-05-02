"""
Accuracy evaluation and error analysis.

For each (company, field, iteration):
  - Compare extracted value to ground truth
  - Compute exact_match (within 2% tolerance) and relative error
  - Classify error type when extraction fails or is inaccurate

Error taxonomy:
  - wrong_line_item : Right section, wrong row
                      e.g. rd_expense: grabbed only R&D portion instead of "Technology and infrastructure" (Amazon)
                      e.g. cost_of_revenue: grabbed Products only instead of Products + Services (Apple)
  - wrong_period    : Value is from a prior or partial year (quarterly figure used)
  - wrong_segment   : Pulled total revenue instead of Americas segment
  - parse_failure   : No value returned (null)
  - hallucination   : Value returned but not traceable to the document
  - unit_error      : Billions vs. millions confusion (off by factor ~1000)
  - correct         : Within 2% tolerance of ground truth
"""

import json
from pathlib import Path
from typing import Literal

import pandas as pd

TOLERANCE = 0.02  # 2% relative tolerance for exact match
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"

ErrorType = Literal[
    "correct", "wrong_line_item", "wrong_period", "wrong_segment",
    "parse_failure", "hallucination", "unit_error", "unknown_error"
]


def relative_error(extracted: float, truth: float) -> float:
    if truth == 0:
        return float("inf")
    return abs(extracted - truth) / abs(truth)


def classify_error(
    field: str,
    extracted: float | None,
    truth: float,
    rel_err: float,
    source: str | None,
) -> ErrorType:
    if extracted is None:
        return "parse_failure"

    if rel_err <= TOLERANCE:
        return "correct"

    source_lower = (source or "").lower()

    # Unit error: off by factor of ~1000
    if rel_err > 0.9 and extracted is not None:
        factor = extracted / truth
        if 900 < factor < 1100:
            return "unit_error"  # extracted in millions, truth in billions or vice versa
        if 0.0009 < factor < 0.0011:
            return "unit_error"

    # Wrong segment: value much larger than truth — pulled total revenue instead of Americas
    if field == "americas_revenue" and extracted > truth * 1.5 and extracted < truth * 10:
        return "wrong_segment"

    # Wrong period: quarterly figure used instead of annual (~25% of annual value)
    if field in ("rd_expense", "cost_of_revenue") and 0.2 < extracted / truth < 0.35:
        return "wrong_period"

    # Wrong line item heuristic: within 2x but not within tolerance
    if 0.5 < extracted / truth < 2:
        return "wrong_line_item"

    return "unknown_error"


def evaluate_run(
    ticker: str,
    iteration: str,
    extracted: dict,
    ground_truth: dict,
) -> list[dict]:
    """
    Compare extracted values to ground truth for one company + iteration.
    Returns a list of row dicts for the results DataFrame.
    """
    rows = []
    company_gt = ground_truth.get(ticker, {})

    field_map = {
        "americas_revenue": company_gt.get("americas_revenue"),
        "rd_expense":       company_gt.get("rd_expense"),
        "cost_of_revenue":  company_gt.get("cost_of_revenue"),
    }

    for field, gt in field_map.items():
        if gt is None:
            continue
        truth_val = gt["value"]

        field_result = extracted.get(field, {})
        # Handle both iteration output shapes (v1/v2 use "value", v4 uses "value_millions")
        ext_val = field_result.get("value") or field_result.get("value_millions")
        source = field_result.get("source") or field_result.get("source_quote") or field_result.get("section")

        if ext_val is not None:
            rel_err = relative_error(ext_val, truth_val)
        else:
            rel_err = None

        error_type = classify_error(
            field,
            ext_val,
            truth_val,
            rel_err if rel_err is not None else float("inf"),
            source,
        )

        rows.append({
            "ticker": ticker,
            "company": ground_truth[ticker]["name"],
            "iteration": iteration,
            "field": field,
            "ground_truth": truth_val,
            "extracted": ext_val,
            "relative_error": rel_err,
            "exact_match": error_type == "correct",
            "error_type": error_type,
            "source": source,
            "confidence": field_result.get("confidence"),
        })

    return rows


def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate accuracy metrics by iteration and field."""
    summary = (
        df.groupby(["iteration", "field"])
        .agg(
            accuracy=("exact_match", "mean"),
            n_companies=("ticker", "count"),
            mean_rel_error=("relative_error", "mean"),
        )
        .reset_index()
    )
    summary["accuracy_pct"] = (summary["accuracy"] * 100).round(1)
    return summary


def load_results() -> pd.DataFrame | None:
    path = RESULTS_DIR / "results.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def save_results(df: pd.DataFrame):
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "results.csv", index=False)
    print(f"Saved {len(df)} rows to results/results.csv")


def print_summary(df: pd.DataFrame):
    summary = compute_summary(df)
    print("\n=== Accuracy by Iteration & Field ===")
    print(summary.to_string(index=False))

    print("\n=== Error Type Distribution ===")
    err_dist = df.groupby(["iteration", "error_type"]).size().unstack(fill_value=0)
    print(err_dist.to_string())


if __name__ == "__main__":
    df = load_results()
    if df is not None:
        print_summary(df)
    else:
        print("No results yet. Run pipeline.py first.")
