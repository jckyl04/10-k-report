"""
Iteration 1 — Baseline
Strategy: Send the full PDF as a Claude document content block.
Single prompt asks for all 3 fields at once. No pre-processing.

Expected weakness: Claude sees the entire 100-300 page document and must
locate the right values across many similar-looking tables. Common failures:
  - Pulls total revenue instead of Americas-only segment
  - Grabs Amazon's total "Technology and infrastructure" line correctly but
    confuses it with standard R&D for other companies
  - Picks gross cost line vs. the total cost_of_revenue for Apple (needs sum)
"""

import json
import re
from pathlib import Path

import openai

PROMPT = """You are a financial data extraction assistant analyzing a 10-K annual report.

STEP 1 — Identify the company name from this report and record it as "company_identified".

STEP 2 — Extract the following three numeric values for the MOST RECENT full fiscal year.
All values must be in MILLIONS of USD. If the report states values "in thousands", divide by 1000.
Extract ANNUAL full-year figures only — never quarterly.

---

FIELD 1: americas_revenue
Revenue from the Americas or North America geographic/segment region ONLY — not total revenue.
- Amazon     → "North America" segment net sales (MD&A segment table)
- Apple      → "Americas" (geographic segment note in the Notes)
- Google     → "United States" (geographic revenue breakdown note)
- Adobe      → "Americas" (geographic segment note)
- Salesforce → "Americas" (geographic segment note)
- Microsoft  → return null (no clean Americas-only split reported)
- Intel      → return null (no clean Americas-only split reported)
- Other companies → look for "Americas", "North America", or "United States" in segment/geographic notes

FIELD 2: rd_expense
Annual Research and Development (or equivalent) spending from the income statement.
- Amazon     → "Technology and infrastructure" line on the Consolidated Statements of Operations
- All others → "Research and development" line on the Consolidated Statements of Operations
Where to look: Operating Expenses section of the income statement

FIELD 3: cost_of_revenue
Direct cost of producing goods/services — the first major expense line on the income statement.
- Amazon     → "Cost of sales"
- Apple      → SUM of "Products" cost of sales + "Services" cost of sales (two separate lines — add them)
- Microsoft  → "Cost of revenue"
- Google     → "Cost of revenues"
- Adobe      → "Cost of revenue"
- Salesforce → "Cost of revenues"
- Intel      → "Cost of revenue"
Where to look: Consolidated Statements of Operations, first line under revenues

---

Return your answer as JSON with this exact structure:
{
  "company_identified": "<company name>",
  "americas_revenue": {"value": <number or null>, "unit": "millions USD", "source": "<label used in document>"},
  "rd_expense":       {"value": <number or null>, "unit": "millions USD", "source": "<label used in document>"},
  "cost_of_revenue":  {"value": <number or null>, "unit": "millions USD", "source": "<label used in document>"},
  "notes": "<any unit conversions or summing performed>"
}

Return ONLY the JSON object, no other text."""


def extract(pdf_path: str, client: openai.OpenAI) -> dict:
    uploaded = client.files.create(file=open(pdf_path, "rb"), purpose="user_data")
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "file", "file": {"file_id": uploaded.id}},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
        )
    finally:
        client.files.delete(uploaded.id)

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    parsed = json.loads(raw)
    # Normalise: flatten {"value": X} wrappers so downstream evaluate_run sees plain dicts
    result = {}
    for field in ("americas_revenue", "rd_expense", "cost_of_revenue"):
        entry = parsed.get(field, {})
        result[field] = {
            "value": entry.get("value"),
            "source": entry.get("source"),
        }
    result["company_identified"] = parsed.get("company_identified")
    result["notes"] = parsed.get("notes")
    return result


if __name__ == "__main__":
    import os
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    pdf = Path(__file__).parent.parent / "data" / "pdfs" / "AAPL_10K.pdf"
    result = extract(str(pdf), client)
    print(json.dumps(result, indent=2))
