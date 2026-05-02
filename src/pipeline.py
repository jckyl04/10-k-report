"""
Main pipeline orchestrator.

Usage:
  python src/pipeline.py                  # Run all iterations
  python src/pipeline.py --iterations v1  # Run only v1
  python src/pipeline.py --tickers AAPL MSFT  # Subset of companies

Steps:
  1. Download PDFs (skips if already present)
  2. Build ground truth (skips if already present)
  3. Run extraction iterations
  4. Evaluate and save results to results/results.csv
"""

import argparse
import json
import os
import sys
from pathlib import Path

import openai
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Ensure src/ and project root are importable
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT))

from download import download_all, COMPANIES
from ground_truth import build_ground_truth, load_ground_truth
from evaluate import evaluate_run, save_results, print_summary

# Import extractors lazily to avoid heavy imports until needed
ITERATIONS = {
    "v1": "iterations.v1_baseline",
    "v2": "iterations.v2_table_parse",
    "v3": "iterations.v3_targeted",
    "v4": "iterations.v4_structured",
}

PDF_DIR = Path(__file__).parent.parent / "data" / "pdfs"
CACHE_DIR = Path(__file__).parent.parent / "data" / "extraction_cache"


def get_extractor(iteration: str):
    import importlib
    mod = importlib.import_module(ITERATIONS[iteration])
    return mod.extract


def load_cache(ticker: str, iteration: str) -> dict | None:
    path = CACHE_DIR / f"{ticker}_{iteration}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def save_cache(ticker: str, iteration: str, result: dict):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{ticker}_{iteration}.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=2)


def run_iteration(
    iteration: str,
    tickers: list[str],
    ground_truth: dict,
    client: openai.OpenAI,
    force: bool = False,
) -> list[dict]:
    extractor = get_extractor(iteration)
    all_rows = []

    for ticker in tqdm(tickers, desc=f"[{iteration}]"):
        # Try cache first
        if not force:
            cached = load_cache(ticker, iteration)
            if cached:
                rows = evaluate_run(ticker, iteration, cached, ground_truth)
                all_rows.extend(rows)
                print(f"  [{ticker}] Loaded from cache.")
                continue

        pdf_path = PDF_DIR / f"{ticker}_10K.pdf"
        if not pdf_path.exists():
            print(f"  [{ticker}] PDF not found, skipping.")
            continue

        try:
            print(f"  [{ticker}] Extracting ({iteration})...")
            result = extractor(str(pdf_path), client)
            save_cache(ticker, iteration, result)
            rows = evaluate_run(ticker, iteration, result, ground_truth)
            all_rows.extend(rows)

            # Quick accuracy preview
            correct = sum(1 for r in rows if r["exact_match"])
            print(f"  [{ticker}] {correct}/{len(rows)} fields correct")
        except Exception as e:
            print(f"  [{ticker}] Error: {e}")

    return all_rows


def main():
    parser = argparse.ArgumentParser(description="10-K extraction pipeline")
    parser.add_argument("--iterations", nargs="+", default=["v1", "v2", "v3", "v4"],
                        choices=["v1", "v2", "v3", "v4"])
    parser.add_argument("--tickers", nargs="+", default=list(COMPANIES.keys()))
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-ground-truth", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run even if cached")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: Set OPENAI_API_KEY environment variable.")
        sys.exit(1)

    # Step 1: Download PDFs
    if not args.skip_download:
        print("\n=== Step 1: Downloading PDFs ===")
        download_all(overwrite=False)
    # Step 2: Ground truth
    if not args.skip_ground_truth:
        gt_path = Path(__file__).parent.parent / "data" / "ground_truth.csv"
        if not gt_path.exists():
            print("\n=== Step 2: Building Ground Truth ===")
            build_ground_truth()
        else:
            print("\n=== Step 2: Ground truth already exists. ===")

    ground_truth = load_ground_truth()

    # Step 3: Run iterations
    client = openai.OpenAI(api_key=api_key)
    all_rows = []

    for iteration in args.iterations:
        print(f"\n=== Iteration: {iteration} ===")
        # rows = run_iteration(iteration, args.tickers, ground_truth, client, force=args.force)
        # all_rows.extend(rows)

    # Step 4: Save and summarize
    if all_rows:
        df = pd.DataFrame(all_rows)
        save_results(df)
        print_summary(df)
    else:
        print("No results generated.")


if __name__ == "__main__":
    main()
