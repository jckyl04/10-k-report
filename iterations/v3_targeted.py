"""
Iteration 3 — Targeted Section Retrieval
Strategy: Two-stage extraction.
  Stage 1: Ask Claude to identify which page numbers contain each field.
  Stage 2: Extract only those pages' text/tables and ask for the value.

Also adds plausibility validation: extracted values are checked against
rough bounds (e.g., rd_expense > 0, americas_revenue < total revenue).

Why this helps: Instead of hoping Claude finds the right table in a 3-section
blob, we let Claude navigate the document first, then read precisely.
"""

import json
import re
from pathlib import Path

import openai
import pdfplumber

LOCATOR_PROMPT = """You are analyzing a 10-K annual report PDF.
Your task is to identify where specific financial data appears.

For each of the following fields, state which page number(s) most likely
contain the answer, and what section/table name to look in.

Fields:
1. americas_revenue — Revenue from Americas or North America segment/geographic breakdown
   (look in MD&A segment tables or "Geographic Information" / "Segment Information" notes)
2. rd_expense — Annual R&D or "Technology and infrastructure" expense from the income statement
   (look in Consolidated Statements of Operations, Operating Expenses section)
3. cost_of_revenue — Cost of revenue / cost of sales from the income statement
   (look in Consolidated Statements of Operations, first line under revenues)

Return JSON:
{
  "americas_revenue": {"pages": [<page numbers>], "section": "<section name>"},
  "rd_expense":       {"pages": [<page numbers>], "section": "<section name>"},
  "cost_of_revenue":  {"pages": [<page numbers>], "section": "<section name>"}
}
Only return the JSON object."""

EXTRACTION_PROMPT = {
    "americas_revenue": """Extract revenue from the Americas or North America region for the MOST RECENT full fiscal year.
This is a SEGMENT or GEOGRAPHIC figure — NOT total revenue.
- Amazon:     "North America" segment net sales (MD&A segment table)
- Apple:      "Americas" (geographic segment note)
- Google:     "United States" (geographic revenue note)
- Adobe/Salesforce: "Americas"
- Microsoft/Intel: return null (no clean Americas split)

If the document states values "in thousands", divide by 1000.

Text from relevant pages:
{context}

Return JSON: {{"value": <millions USD or null>, "source": "<exact label>", "confidence": "high|medium|low"}}""",

    "rd_expense": """Extract Research and Development (or equivalent) expense for the MOST RECENT full fiscal year.
- Amazon: look for "Technology and infrastructure" on the income statement (NOT standard R&D)
- All other companies: look for "Research and development" on the income statement
This is an ANNUAL total from the Operating Expenses section. Never a quarterly figure.
If the document states values "in thousands", divide by 1000.

Text from relevant pages:
{context}

Return JSON: {{"value": <millions USD>, "source": "<exact label>", "confidence": "high|medium|low"}}""",

    "cost_of_revenue": """Extract the total Cost of Revenue for the MOST RECENT full fiscal year.
- Amazon:     "Cost of sales"
- Apple:      SUM of "Products" cost of sales + "Services" cost of sales (add both lines)
- Microsoft:  "Cost of revenue"
- Google:     "Cost of revenues"
- Adobe/Salesforce: "Cost of revenue" or "Cost of revenues"
- Intel:      "Cost of revenue"
This is the first major expense on the income statement, typically the largest single line.
If the document states values "in thousands", divide by 1000.

Text from relevant pages:
{context}

Return JSON: {{"value": <millions USD>, "source": "<exact label or calculation>", "confidence": "high|medium|low"}}""",
}

# Plausibility bounds (millions USD) for big tech companies
PLAUSIBILITY = {
    "americas_revenue": (1_000,   500_000),
    "rd_expense":       (100,     200_000),
    "cost_of_revenue":  (1_000,   600_000),
}


def get_page_text(pdf_path: str, pages: list[int]) -> str:
    """Extract text + tables from specific page numbers."""
    parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num in pages:
            if page_num < 1 or page_num > len(pdf.pages):
                continue
            page = pdf.pages[page_num - 1]
            text = page.extract_text() or ""
            tables = page.extract_tables() or []
            table_texts = []
            for table in tables:
                rows = [" | ".join(str(c or "") for c in row) for row in table]
                table_texts.append("\n".join(rows))
            combined = text
            if table_texts:
                combined += "\n\nTABLES:\n" + "\n---\n".join(table_texts)
            parts.append(f"[Page {page_num}]\n{combined}")
    return "\n\n".join(parts) if parts else "(no text extracted)"


def stage1_locate(pdf_path: str, client: openai.OpenAI) -> dict:
    """Ask the model which pages contain each field."""
    uploaded = client.files.create(file=open(pdf_path, "rb"), purpose="user_data")
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=512,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "file", "file": {"file_id": uploaded.id}},
                    {"type": "text", "text": LOCATOR_PROMPT},
                ],
            }],
        )
    finally:
        client.files.delete(uploaded.id)
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    return json.loads(raw)


def stage2_extract(pdf_path: str, field: str, pages: list[int], client: openai.OpenAI) -> dict:
    """Extract a specific field from the identified pages."""
    expanded = sorted(set(p for base in pages for p in [base - 1, base, base + 1] if p >= 1))
    context = get_page_text(pdf_path, expanded)
    prompt = EXTRACTION_PROMPT[field].format(context=context[:8000])

    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"value": None, "source": raw[:200], "confidence": "low"}


def validate(field: str, value: float | None) -> bool:
    if value is None:
        return False
    lo, hi = PLAUSIBILITY[field]
    return lo <= value <= hi


def extract(pdf_path: str, client: openai.OpenAI) -> dict:
    # Stage 1: locate pages
    locations = stage1_locate(pdf_path, client)

    result = {}
    for field in ("americas_revenue", "rd_expense", "cost_of_revenue"):
        pages = locations.get(field, {}).get("pages", [1, 2, 3])
        res = stage2_extract(pdf_path, field, pages, client)

        # Validation: flag implausible values
        value = res.get("value")
        if not validate(field, value):
            res["validation_flag"] = f"Value {value} outside plausible range for {field}"
            res["confidence"] = "low"

        result[field] = res

    return result


if __name__ == "__main__":
    import os
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    pdf = Path(__file__).parent.parent / "data" / "pdfs" / "AAPL_10K.pdf"
    result = extract(str(pdf), client)
    print(json.dumps(result, indent=2))
