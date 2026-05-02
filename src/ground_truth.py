"""
Build ground truth for the 3 extraction fields.

Fields: americas_revenue, rd_expense, cost_of_revenue
All values in millions USD, FY2025 (most recent annual filing per company).

Sources:
  - AMZN: confirmed from actual 10-K
  - All others: verified from individual 10-K PDFs; fill nulls from PDF extraction
"""

import time
import requests
import pandas as pd
from pathlib import Path

EDGAR_BASE = "https://data.sec.gov"
HEADERS = {"User-Agent": "segmental-takehome adlaonjoseph43@gmail.com"}
DATA_DIR = Path(__file__).parent.parent / "data"

COMPANIES = {
    "AAPL":  {"name": "Apple",      "cik": "0000320193"},
    "MSFT":  {"name": "Microsoft",  "cik": "0000789019"},
    "GOOGL": {"name": "Alphabet",   "cik": "0001652044"},
    "META":  {"name": "Meta",       "cik": "0001326801"},
    "AMZN":  {"name": "Amazon",     "cik": "0001018724"},
    "NVDA":  {"name": "NVIDIA",     "cik": "0001045810"},
    "ORCL":  {"name": "Oracle",     "cik": "0001341439"},
    "ADBE":  {"name": "Adobe",      "cik": "0000796343"},
    "CRM":   {"name": "Salesforce", "cik": "0001108524"},
    "INTC":  {"name": "Intel",      "cik": "0000050863"},
}

# ---------------------------------------------------------------------------
# Manually verified ground truth (millions USD, FY2025)
#
# americas_revenue:
#   Amazon    → "North America" segment net sales
#   Apple     → "Americas" geographic segment
#   Google    → "United States" geographic revenue
#   Adobe     → "Americas" geographic segment
#   Salesforce → "Americas" geographic segment
#   Microsoft → null (no clean Americas split)
#   Intel     → null (no clean Americas split)
#
# rd_expense:
#   Amazon    → "Technology and infrastructure" line on income statement
#   All others → "Research and development" line on income statement
#
# cost_of_revenue:
#   Apple     → sum of Products + Services cost of sales
#   Amazon    → "Cost of sales"
#   Others    → "Cost of revenue" / "Cost of revenues"
# ---------------------------------------------------------------------------
MANUAL_GROUND_TRUTH = {
    "AMZN": {
        "americas_revenue": {"value": 426305, "period": "FY2025", "label": "North America segment net sales"},
        "rd_expense":       {"value": 108521, "period": "FY2025", "label": "Technology and infrastructure"},
        "cost_of_revenue":  {"value": 356414, "period": "FY2025", "label": "Cost of sales"},
    },
    "AAPL": {
        "americas_revenue": {"value": 169658, "period": "FY2025", "label": "Americas segment revenue"},
        "rd_expense":       {"value": 31370,  "period": "FY2025", "label": "Research and development"},
        "cost_of_revenue":  {"value": 217390, "period": "FY2025", "label": "Products + Services cost of sales (summed)"},
    },
    "MSFT": {
        "americas_revenue": None,                                                        # No clean Americas split
        "rd_expense":       {"value": 29510,  "period": "FY2025", "label": "Research and development"},
        "cost_of_revenue":  None,                                                        # Verify from PDF
    },
    "GOOGL": {
        "americas_revenue": {"value": 183143, "period": "FY2025", "label": "United States revenue"},
        "rd_expense":       {"value": 52991,  "period": "FY2025", "label": "Research and development"},
        "cost_of_revenue":  None,                                                        # Verify from PDF
    },
    "META": {
        "americas_revenue": None,   # Verify from PDF
        "rd_expense":       None,   # Verify from PDF
        "cost_of_revenue":  None,   # Verify from PDF
    },
    "NVDA": {
        "americas_revenue": None,   # Verify from PDF
        "rd_expense":       None,   # Verify from PDF
        "cost_of_revenue":  None,   # Verify from PDF
    },
    "ORCL": {
        "americas_revenue": None,   # Verify from PDF
        "rd_expense":       None,   # Verify from PDF
        "cost_of_revenue":  None,   # Verify from PDF
    },
    "ADBE": {
        "americas_revenue": None,   # Verify from PDF
        "rd_expense":       None,   # Verify from PDF
        "cost_of_revenue":  None,   # Verify from PDF
    },
    "CRM": {
        "americas_revenue": None,   # Verify from PDF
        "rd_expense":       None,   # Verify from PDF
        "cost_of_revenue":  None,   # Verify from PDF
    },
    "INTC": {
        "americas_revenue": None,   # No clean Americas split
        "rd_expense":       None,   # Verify from PDF
        "cost_of_revenue":  None,   # Verify from PDF
    },
}

# XBRL concept names — used to auto-fill nulls where standard tags apply
RD_CONCEPTS = [
    "ResearchAndDevelopmentExpense",
    "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
]
COST_CONCEPTS = [
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "CostOfGoodsSold",
]
# Note: No standard XBRL tag for Americas/geographic revenue — always manual.
# Note: Amazon's "Technology and infrastructure" uses a custom XBRL concept,
#       not ResearchAndDevelopmentExpense — AMZN must remain manual.
SKIP_XBRL_RD = {"AMZN"}  # Uses non-standard label


def fetch_xbrl_facts(cik: str) -> dict:
    url = f"{EDGAR_BASE}/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def get_most_recent_annual(facts: dict, concepts: list[str]) -> dict | None:
    """Return the most recent annual value for any of the given XBRL concepts."""
    import datetime

    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for concept in concepts:
        if concept not in us_gaap:
            continue
        usd_entries = us_gaap[concept].get("units", {}).get("USD", [])

        annual = [e for e in usd_entries if e.get("form") == "10-K" and e.get("fp") == "FY"]
        if not annual:
            def is_annual(e):
                try:
                    start = datetime.date.fromisoformat(e["start"])
                    end = datetime.date.fromisoformat(e["end"])
                    return 340 <= (end - start).days <= 380
                except Exception:
                    return False
            annual = [e for e in usd_entries if is_annual(e)]

        if not annual:
            continue

        annual.sort(key=lambda e: e["end"], reverse=True)
        best = annual[0]
        return {
            "value": round(best["val"] / 1_000_000, 1),
            "period": f"FY ending {best['end']}",
            "concept": concept,
        }
    return None


def build_ground_truth(save: bool = True) -> dict:
    """
    Build ground_truth.csv by merging manual values with XBRL auto-fill
    for any ticker that still has nulls for rd_expense or cost_of_revenue.
    """
    ground_truth = {}

    for ticker, info in COMPANIES.items():
        manual = MANUAL_GROUND_TRUTH.get(ticker, {})
        entry = {
            "name": info["name"],
            "americas_revenue": manual.get("americas_revenue"),
            "rd_expense":       manual.get("rd_expense"),
            "cost_of_revenue":  manual.get("cost_of_revenue"),
        }

        # Auto-fill nulls from XBRL where applicable
        needs_xbrl = (
            (entry["rd_expense"] is None and ticker not in SKIP_XBRL_RD)
            or entry["cost_of_revenue"] is None
        )
        if needs_xbrl:
            print(f"[{ticker}] Fetching XBRL facts for auto-fill...")
            try:
                facts = fetch_xbrl_facts(info["cik"])

                if entry["rd_expense"] is None and ticker not in SKIP_XBRL_RD:
                    xbrl_rd = get_most_recent_annual(facts, RD_CONCEPTS)
                    if xbrl_rd:
                        xbrl_rd["label"] = "Research and development (XBRL)"
                        entry["rd_expense"] = xbrl_rd

                if entry["cost_of_revenue"] is None:
                    xbrl_cogs = get_most_recent_annual(facts, COST_CONCEPTS)
                    if xbrl_cogs:
                        xbrl_cogs["label"] = "Cost of revenue (XBRL)"
                        entry["cost_of_revenue"] = xbrl_cogs

                time.sleep(0.3)
            except Exception as e:
                print(f"[{ticker}] XBRL fetch error: {e}")
        else:
            print(f"[{ticker}] Using manual ground truth.")

        ground_truth[ticker] = entry

        # Print summary
        def fmt(v): return f"${v['value']:,.0f}M ({v.get('period','?')})" if v else "null"
        print(f"  americas_revenue: {fmt(entry['americas_revenue'])}")
        print(f"  rd_expense:       {fmt(entry['rd_expense'])}")
        print(f"  cost_of_revenue:  {fmt(entry['cost_of_revenue'])}")

    if save:
        DATA_DIR.mkdir(exist_ok=True)
        out_path = DATA_DIR / "ground_truth.csv"
        rows = []
        for ticker, entry in ground_truth.items():
            row = {"ticker": ticker, "name": entry["name"]}
            for field in ("americas_revenue", "rd_expense", "cost_of_revenue"):
                v = entry.get(field)
                row[f"{field}_value"]  = v["value"]  if v else None
                row[f"{field}_period"] = v["period"] if v else None
                row[f"{field}_label"]  = v["label"]  if v else None
            rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\nSaved to {out_path}")

    return ground_truth


def load_ground_truth() -> dict:
    path = DATA_DIR / "ground_truth.csv"
    if not path.exists():
        raise FileNotFoundError(f"Ground truth not found at {path}. Run ground_truth.py first.")
    df = pd.read_csv(path)
    ground_truth = {}
    for _, row in df.iterrows():
        entry = {"name": row["name"]}
        for field in ("americas_revenue", "rd_expense", "cost_of_revenue"):
            val = row.get(f"{field}")
            # print(val)
            if pd.isna(val):
                entry[field] = None
            else:
                entry[field] = float(val.replace(",", ""))
                # entry[field] = {
                #     "value":  float(val.replace(",", "")),
                #     "period": row[f"{field}_period"],
                #     "label":  row[f"{field}_label"],
                # }
        ground_truth[row["ticker"]] = entry
    print(ground_truth)
    return ground_truth


if __name__ == "__main__":
    build_ground_truth()
