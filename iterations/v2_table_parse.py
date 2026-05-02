"""
Iteration 2 — Better Table Extraction
Strategy: Use pdfplumber to extract all tables from the PDF, then use keyword
proximity to select the most relevant table(s) for each field. Claude receives
only the candidate tables, not the full document.

Why this helps: Reduces irrelevant context, forces Claude to work with structured
tabular data rather than raw text. Eliminates most "wrong table" errors.

Remaining weaknesses: Table extraction quality varies; multi-page tables get split;
company-specific terminology (Amazon's "Technology and infrastructure" vs standard
"Research and development") still causes mismatches without company identification.
"""

import json
import re
from pathlib import Path

import openai
import pdfplumber

# Keywords that indicate each field lives nearby
FIELD_KEYWORDS = {
    "americas_revenue": [
        "americas", "north america", "united states", "geographic",
        "segment revenue", "revenue by geography", "geographic information",
        "net sales", "segment information",
    ],
    "rd_expense": [
        "research and development", "technology and infrastructure",
        "r&d", "research &", "operating expenses",
    ],
    "cost_of_revenue": [
        "cost of revenue", "cost of revenues", "cost of sales",
        "cost of goods", "gross profit", "operating expenses",
    ],
}

FIELD_PROMPT = {
    "americas_revenue": """From the table(s) below (extracted from a 10-K segment or geographic revenue note),
extract the revenue from the Americas or North America region for the MOST RECENT full fiscal year.
This is a SEGMENT or GEOGRAPHIC figure — NOT total consolidated revenue.
- Amazon label:     "North America" (segment net sales table in MD&A)
- Apple label:      "Americas" (geographic segment note)
- Google label:     "United States" (geographic revenue note)
- Adobe/Salesforce: "Americas" (geographic note)
- Microsoft/Intel:  return null — no clean Americas split

If the report states values "in thousands", divide by 1000 to get millions.
Return ONLY as JSON: {{"value": <millions USD or null>, "source": "<exact label from table>"}}""",

    "rd_expense": """From the table(s) below (extracted from a 10-K Consolidated Statements of Operations),
extract the Research and Development (or equivalent) expense for the MOST RECENT full fiscal year.
- Amazon label:     "Technology and infrastructure" (NOT standard R&D — this bundles R&D + infrastructure)
- All other companies: "Research and development"
This line appears under Operating Expenses on the income statement.
Extract the ANNUAL total only — never a quarterly figure.
If the report states values "in thousands", divide by 1000 to get millions.
Return ONLY as JSON: {{"value": <millions USD>, "source": "<exact label from table>"}}""",

    "cost_of_revenue": """From the table(s) below (extracted from a 10-K Consolidated Statements of Operations),
extract the total Cost of Revenue (direct cost of goods/services) for the MOST RECENT full fiscal year.
- Amazon label:     "Cost of sales"
- Apple:            SUM "Products" cost of sales + "Services" cost of sales (two lines — add both)
- Microsoft label:  "Cost of revenue"
- Google label:     "Cost of revenues"
- Adobe/Salesforce: "Cost of revenue" or "Cost of revenues"
- Intel label:      "Cost of revenue"
This is typically the largest single expense line, appearing first under revenues.
If the report states values "in thousands", divide by 1000 to get millions.
Return ONLY as JSON: {{"value": <millions USD>, "source": "<exact label or summing performed>"}}""",
}


def table_to_text(table: list[list]) -> str:
    """Convert a pdfplumber table (list of rows) to a readable text block."""
    lines = []
    for row in table:
        clean = [str(c).strip() if c else "" for c in row]
        lines.append(" | ".join(clean))
    return "\n".join(lines)


def keyword_score(text: str, keywords: list[str]) -> int:
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def extract_tables_from_pdf(pdf_path: str) -> list[dict]:
    """Extract all tables with page number and surrounding text context."""
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_text = (page.extract_text() or "").lower()
            for table in page.extract_tables():
                if not table or len(table) < 2:
                    continue
                table_text = table_to_text(table)
                tables.append({
                    "page": page_num,
                    "text": table_text,
                    "context": page_text[:500],  # page text for keyword matching
                })
    return tables


def get_candidate_tables(tables: list[dict], field: str, top_n: int = 3) -> str:
    """Score all tables by keyword relevance and return the top N as a string."""
    keywords = FIELD_KEYWORDS[field]
    scored = []
    for t in tables:
        score = keyword_score(t["text"] + t["context"], keywords)
        if score > 0:
            scored.append((score, t))

    scored.sort(key=lambda x: -x[0])
    top = scored[:top_n]

    if not top:
        return "(No relevant tables found)"

    parts = []
    for score, t in top:
        parts.append(f"[Page {t['page']}]\n{t['text']}")
    return "\n\n---\n\n".join(parts)


def extract(pdf_path: str, client: openai.OpenAI) -> dict:
    tables = extract_tables_from_pdf(pdf_path)
    result = {}

    for field in ("americas_revenue", "rd_expense", "cost_of_revenue"):
        candidate_text = get_candidate_tables(tables, field)
        prompt = FIELD_PROMPT[field] + f"\n\nTABLE DATA:\n{candidate_text}"

        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.choices[0].message.content.strip()
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
        try:
            result[field] = json.loads(raw)
        except json.JSONDecodeError:
            result[field] = {"value": None, "source": raw[:200]}

    return result


if __name__ == "__main__":
    import os
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    pdf = Path(__file__).parent.parent / "data" / "pdfs" / "AAPL_10K.pdf"
    result = extract(str(pdf), client)
    print(json.dumps(result, indent=2))
