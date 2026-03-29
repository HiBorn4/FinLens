import os
import json
import re
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional, List
from openai import AzureOpenAI

# --- Pydantic model for extraction output ---
class QueryEntities(BaseModel):
    company_name: Optional[str] = None
    report_type: Optional[str] = None
    year_or_quarter: Optional[List[str]] = None

# --- Load environment and initialize Azure OpenAI client ---
load_dotenv()

client = AzureOpenAI(
    api_key=os.getenv("AZURE_API_KEY"),
    azure_endpoint=os.getenv("AZURE_API_BASE"),
    api_version=os.getenv("AZURE_API_VERSION"),
)
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_DEPLOYMENT_NAME")

def extract_query_entities(user_query: str) -> QueryEntities:
    """Extracts company_name, report_type, and year_or_quarter from a financial query using Azure OpenAI."""

    system_prompt = """
    Extract from the user's query:
    - company_name: e.g., 'Tata Motors'
    - report_type: one of [balance sheet, cash flow, profit and loss, ratios, shareholding, income statement]
    - year_or_quarter: list of years or quarters mentioned (e.g., ['2023'], ['FY23'], ['Q1 2023'])

    Rules:
    - Always return year_or_quarter as a list
    - Preserve fiscal formats (e.g., 'FY23'), don't convert
    - For ranges like '2022–2023', return all years
    - Return JSON: { "company_name": ..., "report_type": ..., "year_or_quarter": [...] }
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query}
    ]

    try:
        response = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            temperature=0,
            max_tokens=200,
            response_format={"type": "json_object"}
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("No content in LLM response.")

        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r'\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}', content)
            if not match:
                raise ValueError("No valid JSON found in response.")
            data = json.loads(match.group(0))

        return QueryEntities(**data)

    except Exception:
        return QueryEntities(company_name=None, report_type=None, year_or_quarter=None)
