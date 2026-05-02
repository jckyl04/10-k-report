# 10-K Financial Data Extraction Pipeline

A research pipeline that extracts structured financial data from SEC 10-K PDF filings using iterative LLM-based strategies, evaluates extraction accuracy against authoritative ground truth, and visualizes results in an interactive dashboard.

Built as a take-home project for **Segmental AI** — a knowledge graph company focused on high-accuracy financial document extraction.

---

## Overview

### Problem
General-purpose LLMs applied to complex financial PDFs produce unacceptable error rates. A single wrong label, wrong table, or wrong period can silently corrupt downstream analysis. This project demonstrates a research methodology for measuring and systematically improving extraction accuracy.

### Approach
Three numeric fields are extracted from the most recent 10-K filings of 10 major Big Tech companies. Fields were chosen for their difficulty: each appears in multiple locations in the document under varying labels, making naive single-shot extraction unreliable.

| Field | Why it's hard |
|---|---|
| **Capital Expenditures (CapEx)** | Label varies across companies — "purchases of PP&E", "capital expenditures", "additions to property" — and the cash flow statement contains several similar line items |
| **Stock-Based Compensation (SBC)** | Appears in three places (cash flow non-cash add-back, notes, by-function breakdown) with different values; naive LLMs frequently pull the wrong occurrence or a quarterly figure |
| **US / Americas Revenue** | Each company structures its geographic segment table differently; labels include "United States", "Americas", "North America", "U.S.", and "United States & Canada" |

### Companies
10 Big Tech companies from their most recent annual 10-K filings:

`AAPL` `MSFT` `GOOGL` `META` `AMZN` `NVDA` `ORCL` `ADBE` `CRM` `INTC`

---

## Extraction Iterations

The pipeline runs four increasingly sophisticated extraction strategies and measures accuracy at each stage, enabling a clear view of what causes failures and what fixes them.

### V1 — Baseline
Send the full PDF as a Claude document content block. Single prompt requests all three fields. No preprocessing.

**Failure modes:** Wrong line item, quarterly vs. annual confusion, wrong geographic segment.

### V2 — Table Extraction
Preprocess the PDF with `pdfplumber` to isolate tables. Score tables by keyword proximity to each target field. Send only the top-ranked tables per field — not the entire document.

**Improvement:** Reduces irrelevant context; Claude operates on structured tabular data rather than hundreds of pages of prose.

### V3 — Targeted Section Retrieval
Two-stage extraction:
1. Ask Claude to identify which pages contain each target field.
2. Extract only those pages (± 1 page for context) and request the specific value.

Adds plausibility validation: extracted values are checked against reasonable bounds before being accepted.

**Improvement:** Precise document navigation eliminates most wrong-table errors.

### V4 — Structured Output + Validation + Retry
- Uses Claude `tool_use` to enforce a strict output schema including `source_quote`, `section`, `fiscal_year`, and `confidence`.
- Validates that `source_quote` actually contains a number matching the extracted value.
- Automatically retries with broader context when confidence is `low`.
- Highest accuracy and full provenance trail for every extracted value.

---

## Ground Truth

Accuracy is measured against authoritative sources — not manual estimates.

| Field | Source |
|---|---|
| CapEx | SEC EDGAR XBRL API (`data.sec.gov/api/xbrl/companyfacts/{CIK}.json`) — concept: `PaymentsToAcquirePropertyPlantAndEquipment` |
| SBC | SEC EDGAR XBRL API — concept: `ShareBasedCompensation` |
| US / Americas Revenue | Manually verified from each company's geographic segment footnote (10 values total; no standardized XBRL tag) |

A value is considered correct if the relative error is within **2%** of ground truth (accounts for rounding in reported figures).

### Error Taxonomy

| Error Type | Description |
|---|---|
| `correct` | Within 2% of ground truth |
| `wrong_line_item` | Right section, wrong row (e.g., cumulative vs. annual SBC) |
| `wrong_period` | Value is from a prior or partial period (e.g., one quarter) |
| `wrong_segment` | Pulled total revenue instead of US/Americas |
| `parse_failure` | PDF extraction returned no value |
| `unit_error` | Billions/millions/thousands confusion |
| `hallucination` | Value returned but not present in document |

---

## Project Structure

```
segmental-takehome/
├── data/
│   ├── pdfs/                    # Downloaded 10-K PDFs (auto-populated)
│   ├── ground_truth.json        # Ground truth values per company
│   └── extraction_cache/        # Per-company, per-iteration JSON cache
├── src/
│   ├── download.py              # Download 10-K PDFs from SEC EDGAR
│   ├── ground_truth.py          # Build ground truth via XBRL API
│   ├── evaluate.py              # Accuracy metrics + error classification
│   └── pipeline.py              # Main orchestrator (CLI entry point)
├── iterations/
│   ├── v1_baseline.py           # Naive full-PDF extraction
│   ├── v2_table_parse.py        # pdfplumber table extraction
│   ├── v3_targeted.py           # Two-stage page targeting
│   └── v4_structured.py        # tool_use + source validation + retry
├── results/
│   └── results.csv              # Per-company × field × iteration results
├── app.py                       # Streamlit visualization dashboard
├── requirements.txt
└── .env.example
```

---

## Setup

### Prerequisites
- Python 3.11+
- An [Anthropic API key](https://console.anthropic.com/)

### Install

```bash
git clone <repo>
cd segmental-takehome
pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
```

Edit `.env` and set your API key:

```
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Running the Pipeline

### Full pipeline (all 4 iterations, all 10 companies)

```bash
python src/pipeline.py
```

This will:
1. Download 10-K PDFs from SEC EDGAR (skipped if already present)
2. Build ground truth from the XBRL API (skipped if already present)
3. Run V1 → V4 extraction on each company
4. Save results to `results/results.csv` and print a summary

### Partial runs

```bash
# Run a single iteration
python src/pipeline.py --iterations v1

# Run multiple iterations on a subset of companies
python src/pipeline.py --iterations v3 v4 --tickers AAPL MSFT GOOGL

# Skip download and ground truth steps (PDFs already present)
python src/pipeline.py --skip-download --skip-ground-truth

# Re-run and overwrite cache
python src/pipeline.py --force
```

### Individual module testing

```bash
# Test extraction on a single PDF
python iterations/v4_structured.py

# Rebuild ground truth
python src/ground_truth.py

# Print accuracy summary from existing results
python src/evaluate.py
```

---

## Visualization Dashboard

```bash
streamlit run app.py
```

The dashboard has three views:

**Accuracy Dashboard**
- Bar chart: accuracy per field broken out by iteration
- Line chart: overall accuracy trend (V1 → V4)
- Heatmap: per-company accuracy for the latest iteration

**Data Explorer**
- Side-by-side bar chart: extracted value vs. ground truth per company
- Detail table with relative error, error type, and source snippet
- Filterable by iteration and field

**Error Analysis**
- Stacked bar: error type distribution across iterations
- Pie chart: error breakdown for the latest iteration
- Failure case table: every incorrect extraction with its source

---

## Tech Stack

| Purpose | Library |
|---|---|
| LLM extraction | `anthropic` (claude-sonnet-4-6) |
| PDF parsing | `pdfplumber`, `PyMuPDF` |
| Ground truth | SEC EDGAR XBRL REST API |
| Data processing | `pandas` |
| Visualization | `streamlit`, `plotly` |
| PDF download | `requests` |

---

## Key Design Decisions

**Why Claude's native PDF support for V1?**
Claude accepts PDFs as document content blocks, enabling a true zero-preprocessing baseline. This isolates the contribution of each subsequent improvement.

**Why XBRL for ground truth?**
SEC EDGAR's Inline XBRL data is machine-readable and filed by the companies themselves — the same authoritative source as the PDFs. It eliminates annotation bias and scales to any number of companies.

**Why tool_use for V4?**
Forcing a structured schema with `source_quote` makes every extraction auditable. Validating that the quote actually contains the extracted number catches hallucinations that would otherwise pass silently.

**Why these three fields?**
They represent three distinct failure modes: label ambiguity (CapEx), multi-location data (SBC), and structural variation (geographic revenue). Fixing each requires a different technique, making the improvement curve meaningful.
