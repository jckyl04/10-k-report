"""
Download 10-K PDFs from SEC EDGAR for the 10 target companies.
Uses the EDGAR full-text search API to locate the most recent 10-K filing,
then downloads the primary PDF document.
"""

import os
import time
import requests
from pathlib import Path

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

EDGAR_BASE = "https://data.sec.gov"
HEADERS = {"User-Agent": "segmental-takehome adlaonjoseph43@gmail.com"}
PDF_DIR = Path(__file__).parent.parent / "data" / "pdfs"


def get_latest_10k_accession(cik: str) -> str | None:
    """Return the accession number of the most recent 10-K for a CIK."""
    url = f"{EDGAR_BASE}/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=10-K&dateb=&owner=include&count=5&search_text=&output=atom"
    # Use submissions API instead — more reliable
    submissions_url = f"{EDGAR_BASE}/submissions/CIK{cik.zfill(10)}.json"
    r = requests.get(submissions_url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()

    filings = data.get("filings", {}).get("recent", {})
    forms = filings.get("form", [])
    accessions = filings.get("accessionNumber", [])
    dates = filings.get("filingDate", [])

    for form, accession, date in zip(forms, accessions, dates):
        if form == "10-K":
            return accession, date
    return None, None


def get_pdf_url(cik: str, accession: str) -> str | None:
    """Find the primary PDF document URL within a filing."""
    acc_clean = accession.replace("-", "")
    index_url = f"{EDGAR_BASE}/Archives/edgar/data/{int(cik)}/{acc_clean}/{accession}-index.json"
    r = requests.get(index_url, headers=HEADERS, timeout=30)
    if r.status_code != 200:
        # Try alternate index path
        index_url = f"{EDGAR_BASE}/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=10-K&dateb=&owner=include&count=1&output=atom"
        return None

    data = r.json()
    documents = data.get("documents", [])

    # Prefer the primary 10-K PDF
    pdf_candidates = []
    for doc in documents:
        doc_name = doc.get("name", "").lower()
        doc_type = doc.get("type", "")
        if doc_name.endswith(".pdf") and doc_type in ("10-K", ""):
            pdf_candidates.append(doc["name"])

    if not pdf_candidates:
        # Fallback: any PDF
        for doc in documents:
            if doc.get("name", "").lower().endswith(".pdf"):
                pdf_candidates.append(doc["name"])

    if not pdf_candidates:
        return None

    # Pick the largest-named (usually the full report, not exhibits)
    primary = pdf_candidates[0]
    return f"{EDGAR_BASE}/Archives/edgar/data/{int(cik)}/{acc_clean}/{primary}"


def download_pdf(url: str, dest: Path) -> bool:
    """Stream download a PDF to dest."""
    r = requests.get(url, headers=HEADERS, stream=True, timeout=120)
    if r.status_code != 200:
        return False
    with open(dest, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
    return True


def download_all(overwrite: bool = False) -> dict:
    """Download 10-K PDFs for all companies. Returns {ticker: path}."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    for ticker, info in COMPANIES.items():
        dest = PDF_DIR / f"{ticker}_10K.pdf"
        if dest.exists() and not overwrite:
            print(f"[{ticker}] Already downloaded, skipping.")
            results[ticker] = str(dest)
            continue

        print(f"[{ticker}] Fetching filing index...")
        try:
            accession, filing_date = get_latest_10k_accession(info["cik"])
            if not accession:
                print(f"[{ticker}] No 10-K found.")
                continue

            print(f"[{ticker}] Latest 10-K: {accession} ({filing_date})")
            pdf_url = get_pdf_url(info["cik"], accession)

            if not pdf_url:
                print(f"[{ticker}] Could not find PDF URL — using fallback viewer URL.")
                # Store the accession so user can manually download if needed
                results[ticker] = f"MANUAL:{accession}"
                continue

            print(f"[{ticker}] Downloading from {pdf_url}")
            if download_pdf(pdf_url, dest):
                size_mb = dest.stat().st_size / 1_000_000
                print(f"[{ticker}] Saved to {dest} ({size_mb:.1f} MB)")
                results[ticker] = str(dest)
            else:
                print(f"[{ticker}] Download failed.")

            time.sleep(0.5)  # Respect EDGAR rate limits
        except Exception as e:
            print(f"[{ticker}] Error: {e}")

    return results


if __name__ == "__main__":
    results = download_all()
    print("\nSummary:")
    for ticker, path in results.items():
        print(f"  {ticker}: {path}")
