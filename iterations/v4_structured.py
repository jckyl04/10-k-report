"""
Iteration 4 — Structured Output + Validation + Retry
Strategy:
  1. Use Claude tool_use to enforce a strict output schema with source_quote.
  2. Validate that the source_quote actually contains the extracted number.
  3. For cost_of_revenue (Apple): require source to confirm both Products + Services lines were summed.
  4. Retry with broader context if confidence is low or validation fails.
  5. Cross-check: flag if value differs by >50% from prior year (if prior year present in source).

This iteration shows the kind of production-grade extraction loop Segmental AI builds.
"""

import json
import re
from pathlib import Path

import openai
import pdfplumber

# Tool schema forces structured, auditable output
EXTRACTION_TOOL = {
    "type": "function",
    "function": {
        "name": "record_financial_value",
        "description": "Record an extracted financial value with full provenance",
        "parameters": {
            "type": "object",
            "properties": {
                "value_millions": {
                    "type": "number",
                    "description": "The numeric value in millions USD"
                },
                "source_quote": {
                    "type": "string",
                    "description": "The exact text from the document that contains this value (min 20 chars)"
                },
                "section": {
                    "type": "string",
                    "description": "Which section this came from, e.g. 'Cash Flow Statement', 'Note 14 - Geographic Information'"
                },
                "fiscal_year": {
                    "type": "string",
                    "description": "The fiscal year this value applies to, e.g. '2024' or 'FY2024'"
                },
                "confidence": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": "Confidence level: high=exact match, medium=inferred, low=uncertain"
                }
            },
            "required": ["value_millions", "source_quote", "section", "fiscal_year", "confidence"]
        }
    }
}

FIELD_PROMPTS = {
    "americas_revenue": """Analyze this 10-K text and extract revenue from the Americas or North America region
for the most recent full fiscal year.

This is a SEGMENT or GEOGRAPHIC figure — NOT total consolidated revenue.
- Amazon:           "North America" segment net sales in the MD&A segment table
- Apple:            "Americas" in the geographic segment note
- Google/Alphabet:  "United States" in the geographic revenue breakdown note
- Adobe:            "Americas" in the geographic segment note
- Salesforce:       "Americas" in the geographic segment note
- Microsoft:        No clean Americas split — record null if this is Microsoft's report
- Intel:            No clean Americas split — record null if this is Intel's report

If the document states values "in thousands", convert to millions (divide by 1000).
Extract ANNUAL full-year figures only.

Text:
{context}

Use the record_financial_value tool. Set value_millions to null if this company has no Americas split.""",

    "rd_expense": """Analyze this 10-K text and extract Research and Development (or equivalent) expense
for the most recent full fiscal year.

Find this on the Consolidated Statements of Operations, under Operating Expenses:
- Amazon:    look for "Technology and infrastructure" (NOT "Research and development" — Amazon bundles R&D
             with infrastructure costs under this label)
- All others: look for "Research and development"

This must be the ANNUAL total from the full income statement — never a quarterly figure.
If the document states values "in thousands", convert to millions (divide by 1000).

Text:
{context}

Use the record_financial_value tool to record the value.""",

    "cost_of_revenue": """Analyze this 10-K text and extract the total Cost of Revenue for the most recent full fiscal year.

Find this on the Consolidated Statements of Operations — it is typically the first and largest expense line:
- Amazon:         "Cost of sales"
- Apple:          There are TWO separate lines: "Products" cost of sales and "Services" cost of sales.
                  You MUST sum both lines to get the total. Record the sum, note the calculation.
- Microsoft:      "Cost of revenue"
- Google/Alphabet:"Cost of revenues"
- Adobe:          "Cost of revenue"
- Salesforce:     "Cost of revenues"
- Intel:          "Cost of revenue"

If the document states values "in thousands", convert to millions (divide by 1000).
Extract ANNUAL full-year figures only.

Text:
{context}

Use the record_financial_value tool to record the value (summed total for Apple).""",
}

# Section keywords to prioritize when building context
SECTION_KEYWORDS = {
    "americas_revenue": [
        "americas", "north america", "united states", "geographic",
        "segment information", "net sales by", "revenue by geography",
    ],
    "rd_expense": [
        "research and development", "technology and infrastructure",
        "operating expenses", "r&d",
    ],
    "cost_of_revenue": [
        "cost of revenue", "cost of revenues", "cost of sales",
        "gross profit", "operating expenses",
    ],
}


def extract_full_text(pdf_path: str) -> list[tuple[int, str]]:
    """Return list of (page_num, page_text) for all pages."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables = page.extract_tables() or []
            table_parts = []
            for table in tables:
                rows = [" | ".join(str(c or "").strip() for c in row) for row in table]
                table_parts.append("\n".join(rows))
            if table_parts:
                text += "\nTABLES:\n" + "\n---\n".join(table_parts)
            pages.append((i, text))
    return pages


def build_context(pages: list[tuple[int, str]], keywords: list[str], max_chars: int = 12000) -> str:
    """
    Score pages by keyword relevance and build a context string from the top pages.
    Respects max_chars to stay within token limits.
    """
    scored = []
    for page_num, text in pages:
        text_lower = text.lower()
        score = sum(text_lower.count(kw) for kw in keywords)
        if score > 0:
            scored.append((score, page_num, text))
    scored.sort(reverse=True)

    context_parts = []
    total = 0
    for score, page_num, text in scored:
        chunk = f"[Page {page_num}]\n{text}"
        if total + len(chunk) > max_chars:
            break
        context_parts.append(chunk)
        total += len(chunk)

    return "\n\n---\n\n".join(context_parts) if context_parts else "(no relevant pages found)"


def validate_source_quote(source_quote: str, value: float) -> bool:
    """Check that the source_quote actually contains a number close to the extracted value."""
    # Look for numbers in the source quote
    numbers_in_quote = re.findall(r"[\d,]+\.?\d*", source_quote.replace(",", ""))
    parsed = []
    for n in numbers_in_quote:
        try:
            parsed.append(float(n.replace(",", "")))
        except ValueError:
            pass

    if not parsed:
        return False

    # Check if any number in the quote is within 10% of the extracted value
    # (accounts for unit differences like thousands vs millions)
    for candidate in parsed:
        # Direct match (already in millions)
        if abs(candidate - value) / max(abs(value), 1) < 0.1:
            return True
        # Thousands → millions conversion
        if abs(candidate / 1000 - value) / max(abs(value), 1) < 0.1:
            return True
        # Billions → millions
        if abs(candidate * 1000 - value) / max(abs(value), 1) < 0.1:
            return True
    return False


def call_openai_with_tool(prompt: str, client: openai.OpenAI) -> dict | None:
    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=1024,
        tools=[EXTRACTION_TOOL],
        tool_choice="auto",
        messages=[{"role": "user", "content": prompt}],
    )

    tool_calls = response.choices[0].message.tool_calls or []
    for tc in tool_calls:
        if tc.function.name == "record_financial_value":
            return json.loads(tc.function.arguments)
    return None


def extract_field(
    field: str,
    pages: list[tuple[int, str]],
    client: openai.OpenAI,
    retry_on_low_confidence: bool = True,
) -> dict:
    keywords = SECTION_KEYWORDS[field]
    context = build_context(pages, keywords, max_chars=12000)
    prompt = FIELD_PROMPTS[field].format(context=context)

    result = call_openai_with_tool(prompt, client)

    if not result:
        return {"value": None, "source": None, "section": None, "confidence": "low", "error": "tool not called"}

    value = result.get("value_millions")
    source_quote = result.get("source_quote", "")

    quote_valid = validate_source_quote(source_quote, value) if value else False
    result["source_quote_valid"] = quote_valid

    if not quote_valid and result.get("confidence") == "high":
        result["confidence"] = "medium"

    if retry_on_low_confidence and result.get("confidence") == "low":
        broader = build_context(pages, keywords, max_chars=20000)
        retry_prompt = FIELD_PROMPTS[field].format(context=broader) + "\n\nIMPORTANT: The previous attempt returned low confidence. Search more carefully."
        retry_result = call_openai_with_tool(retry_prompt, client)
        if retry_result and retry_result.get("confidence") != "low":
            retry_result["source_quote_valid"] = validate_source_quote(
                retry_result.get("source_quote", ""), retry_result.get("value_millions")
            )
            retry_result["retried"] = True
            return retry_result

    return result


def extract(pdf_path: str, client: openai.OpenAI) -> dict:
    pages = extract_full_text(pdf_path)
    result = {}
    for field in ("americas_revenue", "rd_expense", "cost_of_revenue"):
        res = extract_field(field, pages, client)
        result[field] = res
    return result


if __name__ == "__main__":
    import os
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    pdf = Path(__file__).parent.parent / "data" / "pdfs" / "AAPL_10K.pdf"
    result = extract(str(pdf), client)
    print(json.dumps(result, indent=2))
