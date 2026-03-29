import os
import json
import re
import asyncio
import aiohttp
import streamlit as st
import requests
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from firecrawl_tool import scrape_and_save_data
from entity_extract import extract_query_entities
from openai import AzureOpenAI

# ---- Constants ----
OUTPUT_FOLDER = "Output Data"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ---- Load environment variables ----
load_dotenv()
AZURE_OPENAI_API_KEY = os.getenv("AZURE_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_API_BASE")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_API_VERSION")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_DEPLOYMENT_NAME")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# Initialize Azure OpenAI client for direct LLM calls
aoai_client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_version=AZURE_OPENAI_API_VERSION
)

def serper_web_search(query: str, num_results: int = 10) -> List[Dict]:
    """
    Perform web search using Serper API.
    
    Args:
        query: Search query string
        num_results: Number of results to return (max 10)
        
    Returns:
        List of search results with title, link, and snippet
    """
    try:
        url = "https://google.serper.dev/search"
        headers = {
            "X-API-KEY": SERPER_API_KEY,
            "Content-Type": "application/json"
        }
        payload = {
            "q": query,
            "num": min(num_results, 10)  # Serper API max is 10
        }
        
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        # Extract organic results
        results = []
        if 'organic' in data:
            for result in data['organic']:
                results.append({
                    'title': result.get('title', ''),
                    'link': result.get('link', ''),
                    'snippet': result.get('snippet', '')
                })
        
        return results
        
    except Exception as e:
        print(f"Serper API search failed: {str(e)}")
        return []

def clean_url(url: str) -> str:
    url = re.sub(r'(\d+)$', '', url).rstrip('/')
    return url

async def scrape_single_site(session, company_name, report_type, site, year):
    """
    Helper function to handle scraping for a single site asynchronously.
    
    Args:
        session: aiohttp client session
        company_name: Name of the company
        report_type: Type of financial report
        site: Website to scrape
        year: Financial year
        
    Returns:
        tuple: (result_dict, foldername, json_content) where foldername is the path to saved markdown
    """
    try:
        print(f"[DEBUG] Processing {site} for {company_name} {report_type} {year}")
        
        # Prepare search query
        search_query = f"{company_name} {report_type} consolidated {year} {site}"
        print(f"[DEBUG] Search query: {search_query}")
        
        # Use Serper API to search for URLs
        try:
            search_results = serper_web_search(search_query, num_results=5)
            print(f"[DEBUG] Found {len(search_results)} search results from {site}")
        except Exception as e:
            print(f"[ERROR] Search failed for {site}: {str(e)}")
            return {'site': site, 'error': f'Search failed: {str(e)}', 'year': year}, None, None
        
        if not search_results:
            print(f"[INFO] No search results found for {site}")
            return {'site': site, 'error': 'No search results found', 'year': year}, None, None
        
        # Use LLM to extract the best URL from search results
        system_prompt = """You are a Financial Data Search Specialist. Your goal is to find the most relevant consolidated financial report URL from search results.

Guidelines:
- Look for URLs that contain "consolidated" in the path
- For moneycontrol.com: Look for URLs with "/consolidated-" followed by report type
- For screener.in: Look for URLs with "/consolidated/" in the path
- Ensure the URL matches the requested financial report type
- Return ONLY the best matching URL as a string, or "Not Found" if no suitable URL is found

Expected output: A single URL string or "Not Found"."""

        # Format search results for LLM
        results_text = "\n".join([
            f"{i+1}. {result['title']}\n   URL: {result['link']}\n   Snippet: {result['snippet']}"
            for i, result in enumerate(search_results)
        ])

        user_prompt = f"""Search Query: {search_query}

Search Results:
{results_text}

Please analyze these search results and return the best matching consolidated financial report URL for {company_name} {report_type} {year} on {site}.

Return ONLY the URL as a string, or "Not Found" if no suitable URL is found."""

        # Call the LLM to extract the best URL
        print(f"[DEBUG] Calling LLM to extract URL from {site}...")
        response = aoai_client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        raw_output = response.choices[0].message.content.strip()
        print(f"[DEBUG] LLM output from {site}: {raw_output}")
        
        matched_url = None
        
        if raw_output and raw_output.strip():
            try:
                # Try to parse as JSON first
                parsed_output = json.loads(raw_output)
                if isinstance(parsed_output, dict):
                    matched_url = parsed_output.get("url") or parsed_output.get("matched_url")
                elif isinstance(parsed_output, str) and parsed_output.startswith("http"):
                    matched_url = parsed_output
                elif raw_output.lower() == "not found":
                    print(f"[INFO] No suitable URL found for {site}")
                    return {'site': site, 'error': 'No suitable URL found', 'year': year}, None, None
            except json.JSONDecodeError:
                # If not JSON, try to extract URL directly
                raw_url = raw_output.strip().strip('"').strip("'")
                if raw_url.startswith("http"):
                    matched_url = raw_url
                elif raw_url.lower() == "not found":
                    print(f"[INFO] No suitable URL found for {site}")
                    return {'site': site, 'error': 'No suitable URL found', 'year': year}, None, None
            except Exception as e:
                print(f"[WARNING] Error parsing output for {site}: {str(e)}")
        
        # If we have a valid URL, try to scrape it
        if matched_url and isinstance(matched_url, str) and matched_url.startswith("http"):
            # Clean the URL
            matched_url = clean_url(matched_url)
            print(f"[DEBUG] Found URL to scrape: {matched_url}")
            try:
                foldername, json_content = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: scrape_and_save_data(matched_url, company_name, report_type, site, year)
                )
                
                if foldername is None:
                    print(f"[WARNING] Scraping failed for {matched_url}")
                    return {'site': site, 'url': matched_url, 'error': 'Scraping failed', 'year': year}, None, None
                    
                print(f"[DEBUG] Successfully scraped and saved to {foldername}")
                result = {'site': site, 'url': matched_url, 'year': year}
                if json_content:
                    result['json_content'] = json_content
                return result, foldername, json_content
                
            except Exception as e:
                error_msg = f"Could not scrape {matched_url} - {str(e)}"
                print(f"[ERROR] {error_msg}")
                import traceback
                traceback.print_exc()
                return {'site': site, 'url': matched_url, 'error': error_msg, 'year': year}, None, None
        
        # If we got here, no valid URL was found
        error_msg = f"No valid URL found in response from {site}"
        print(f"[WARNING] {error_msg}")
        return {'site': site, 'error': error_msg, 'year': year}, None, None
        
    except Exception as e:
        error_msg = f"Error processing {site}: {str(e)}"
        print(f"[ERROR] {error_msg}")
        import traceback
        traceback.print_exc()
        return {'site': site, 'error': str(e), 'year': year}, None, None
    
    return None, None, None

async def financial_search_async(company_name: str, report_type: str, years: list[str]):

    print(f"[DEBUG] Starting financial_search_async for {company_name}, {report_type}, years: {years}")
    
    # Prepare sites to search (can be expanded or made configurable)
    sites = ["moneycontrol.com", "screener.in"]  # Reduced to most reliable sources
    print(f"[DEBUG] Will search these sites: {sites}")
    
    # Create a session for async HTTP requests
    async with aiohttp.ClientSession() as session:
        all_results = []
        errors = []
        foldername = None
        all_json_contents = []
        
        # For each year, create tasks for each site
        for year in years:
            print(f"[DEBUG] Processing year: {year}")
            tasks = [
                scrape_single_site(
                    session=session,
                    company_name=company_name,
                    report_type=report_type,
                    site=site,
                    year=year
                )
                for site in sites
            ]
            
            try:
                # Run all tasks for this year concurrently
                print(f"[DEBUG] Running {len(tasks)} tasks for year {year}")
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                # Process results for this year
                successful_results = []
                for i, result in enumerate(results):
                    site = sites[i % len(sites)]  # Get corresponding site
                    
                    if isinstance(result, Exception):
                        error_msg = f"Error in task for {site}: {str(result)}"
                        print(f"[ERROR] {error_msg}")
                        errors.append(error_msg)
                        continue
                        
                    if isinstance(result, tuple) and len(result) >= 2 and result[0]:
                        result_dict = result[0]
                        result_foldername = result[1] if len(result) > 1 else None
                        result_json = result[2] if len(result) > 2 else None
                        
                        # Debug: Check what type result_json actually is
                        print(f"[DEBUG] result_json type: {type(result_json)}, value: {result_json}")
                        
                        # Add year information to the result
                        result_dict['year'] = year
                        successful_results.append(result_dict)
                        
                        # If we have a foldername from any successful scrape, use it
                        if result_foldername:
                            foldername = result_foldername
                            print(f"[DEBUG] Using foldername from {site}: {foldername}")
                        
                        # If we have JSON content, collect it
                        if result_json:
                            print(f"[DEBUG] Processing result_json of type: {type(result_json)}")
                            print(f"[DEBUG] result_json attributes: {dir(result_json)}")
                            
                            # Handle different types of JSON content
                            if isinstance(result_json, str):
                                print(f"[DEBUG] JSON content received from {site} (Year: {year}):")
                                print("-" * 80)
                                print(result_json[:1000])  # Print first 1000 chars to avoid huge output
                                if len(result_json) > 1000:
                                    print("... (truncated)")
                                print("-" * 80)
                                all_json_contents.append(result_json)
                            elif hasattr(result_json, 'model_dump_json'):  # Pydantic v2
                                try:
                                    # Convert Pydantic model to JSON string
                                    json_str = result_json.model_dump_json()
                                    print(f"[DEBUG] Pydantic v2 JSON content received from {site} (Year: {year}):")
                                    print("-" * 80)
                                    print(json_str[:1000])  # Print first 1000 chars
                                    if len(json_str) > 1000:
                                        print("... (truncated)")
                                    print("-" * 80)
                                    all_json_contents.append(json_str)
                                    
                                    # Save JSON file
                                    json_filename = f"{foldername}/{site.replace('.', '_')}.json"
                                    with open(json_filename, 'w', encoding='utf-8') as f:
                                        f.write(json_str)
                                    print(f"[DEBUG] JSON file saved: {json_filename}")
                                    
                                except Exception as e:
                                    print(f"[ERROR] Could not convert Pydantic v2 model to JSON: {e}")
                                    # Try to convert to dict first
                                    try:
                                        json_dict = result_json.model_dump()
                                        json_str = json.dumps(json_dict, indent=2)
                                        all_json_contents.append(json_str)
                                        
                                        # Save JSON file
                                        json_filename = f"{foldername}/{site.replace('.', '_')}.json"
                                        with open(json_filename, 'w', encoding='utf-8') as f:
                                            f.write(json_str)
                                        print(f"[DEBUG] JSON file saved: {json_filename}")
                                        
                                    except Exception as e2:
                                        print(f"[ERROR] Could not convert Pydantic v2 model to dict: {e2}")
                            elif hasattr(result_json, 'json') and callable(getattr(result_json, 'json')):  # Pydantic v1
                                try:
                                    # Convert Pydantic model to JSON string
                                    json_str = result_json.json()
                                    print(f"[DEBUG] Pydantic v1 JSON content received from {site} (Year: {year}):")
                                    print("-" * 80)
                                    print(json_str[:1000])  # Print first 1000 chars
                                    if len(json_str) > 1000:
                                        print("... (truncated)")
                                    print("-" * 80)
                                    all_json_contents.append(json_str)
                                    
                                    # Save JSON file
                                    json_filename = f"{foldername}/{site.replace('.', '_')}.json"
                                    with open(json_filename, 'w', encoding='utf-8') as f:
                                        f.write(json_str)
                                    print(f"[DEBUG] JSON file saved: {json_filename}")
                                    
                                except Exception as e:
                                    print(f"[ERROR] Could not convert Pydantic v1 model to JSON: {e}")
                                    # Try to convert to dict first
                                    try:
                                        json_dict = result_json.dict()
                                        json_str = json.dumps(json_dict, indent=2)
                                        all_json_contents.append(json_str)
                                        
                                        # Save JSON file
                                        json_filename = f"{foldername}/{site.replace('.', '_')}.json"
                                        with open(json_filename, 'w', encoding='utf-8') as f:
                                            f.write(json_str)
                                        print(f"[DEBUG] JSON file saved: {json_filename}")
                                        
                                    except Exception as e2:
                                        print(f"[ERROR] Could not convert Pydantic v1 model to dict: {e2}")
                            elif isinstance(result_json, dict):
                                # Convert dict to JSON string
                                json_str = json.dumps(result_json, indent=2)
                                all_json_contents.append(json_str)
                                
                                # Save JSON file
                                json_filename = f"{foldername}/{site.replace('.', '_')}.json"
                                with open(json_filename, 'w', encoding='utf-8') as f:
                                    f.write(json_str)
                                print(f"[DEBUG] JSON file saved: {json_filename}")
                                
                            else:
                                print(f"[WARNING] result_json is of unexpected type: {type(result_json)}. Skipping JSON content.")
                                # Try to convert to string as last resort
                                try:
                                    json_str = str(result_json)
                                    print(f"[DEBUG] Converted to string: {json_str[:200]}...")
                                    all_json_contents.append(json_str)
                                except Exception as e:
                                    print(f"[ERROR] Could not convert result_json to string: {e}")
                
                if successful_results:
                    all_results.extend(successful_results)
                    print(f"[DEBUG] Added {len(successful_results)} successful results for year {year}")
                    print(f"[DEBUG] Collected {len(all_json_contents)} JSON contents so far")
                
            except Exception as e:
                error_msg = f"Error processing year {year}: {str(e)}"
                print(f"[ERROR] {error_msg}")
                import traceback
                traceback.print_exc()
                errors.append(error_msg)
        
        # After processing all years
        if not all_results and errors:
            error_summary = "\n".join(errors[:3])
            print(f"[ERROR] No results found. Errors: {error_summary}")
            return [], error_summary, None
            
        if not all_results:
            error_msg = "No financial data found for the given query"
            print(f"[ERROR] {error_msg}")
            return [], error_msg, None
            
    print(f"[DEBUG] Search completed. Found {len(all_results)} results. Using foldername: {foldername}")
    print(f"[DEBUG] Total JSON contents collected: {len(all_json_contents)}")
    return all_results, foldername or "", all_json_contents  # Ensure foldername is never None

def financial_search(company_name: str, report_type: str, years: list[str]):
    processed_years = set()

    for year in years:
        if not year:
            continue
        year = str(year).strip()

        # Handle fiscal years (e.g., FY23)
        if year.upper().startswith('FY') and year[2:].isdigit():
            suffix = int(year[2:])
            century = (datetime.now().year // 100) * 100
            full_year = century + suffix if suffix <= (datetime.now().year % 100) + 1 else century - 100 + suffix
            processed_years.add(str(full_year))

        # Handle year ranges (e.g., 2021–2023)
        elif '-' in year:
            parts = [p.strip() for p in year.split('-')]
            if len(parts) == 2 and all(p.isdigit() for p in parts):
                start, end = sorted(map(int, parts))
                processed_years.update(str(y) for y in range(start, end + 1))

        # Handle single calendar years
        elif year.isdigit():
            processed_years.add(year)

    years = sorted(processed_years, key=int)
    if not years:
        years = [str(datetime.now().year)]

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        results, foldername, json_contents = loop.run_until_complete(
            financial_search_async(company_name, report_type, years)
        )

        if not results and isinstance(foldername, str) and foldername.startswith("Error"):
            return [], foldername, None

        return results, foldername, json_contents

    except Exception as e:
        return [], f"Error in financial search: {e}", None

    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()

def extract_and_report(user_query, markdown_folder, company_name, report_type, years):
    print(f"[DEBUG] Starting extract_and_report for {company_name}, {report_type}, years: {years}")
    json_contents = []
    
    # Validate markdown_folder path (now contains both markdown and JSON files)
    if not markdown_folder or not isinstance(markdown_folder, (str, os.PathLike)) or not os.path.exists(markdown_folder):
        error_msg = f"Data folder not found or invalid: {markdown_folder}"
        print(f"[ERROR] {error_msg}")
        return "No data found. Please run the search first.", None
    
    print(f"[DEBUG] Looking for JSON files in: {markdown_folder}")
    
    # If years is a string, convert it to a list
    if isinstance(years, str):
        years = [years]
    
    # Collect JSON files for all specified years
    found_files = False
    print(f"[DEBUG] Available files in directory: {os.listdir(markdown_folder)}")
    
    # Look for JSON files
    try:
        files_found = 0
        for fname in os.listdir(markdown_folder):
            if fname.endswith('.json'):
                print(f"[DEBUG] Found JSON file: {fname}")
                file_path = os.path.join(markdown_folder, fname)
                
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        json_content = f.read()
                        if json_content.strip():
                            json_contents.append(json_content)
                            found_files = True
                            files_found += 1
                            print(f"[DEBUG] Successfully read JSON file: {file_path} (size: {len(json_content)} bytes)")
                        else:
                            print(f"[WARNING] Empty JSON file: {file_path}")
                except Exception as e:
                    print(f"[ERROR] Error reading JSON file {file_path}: {str(e)}")
                    
        print(f"[DEBUG] Found {files_found} JSON files")
    except Exception as e:
        print(f"[ERROR] Error listing directory {markdown_folder}: {str(e)}")
    
    # If no JSON files found, try to find markdown files as fallback
    if not found_files:
        print("[DEBUG] No JSON files found, trying to find markdown files as fallback")
        try:
            for fname in os.listdir(markdown_folder):
                if fname.endswith('.md'):
                    print(f"[DEBUG] Found markdown file: {fname}")
                    file_path = os.path.join(markdown_folder, fname)
                    
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            markdown_content = f.read()
                            if markdown_content.strip():
                                # Convert markdown to a simple JSON-like structure for processing
                                json_like_content = json.dumps({
                                    "source": fname.replace('.md', ''),
                                    "content": markdown_content,
                                    "type": "markdown"
                                }, indent=2)
                                json_contents.append(json_like_content)
                                found_files = True
                                print(f"[DEBUG] Successfully converted markdown to JSON-like format: {file_path}")
                    except Exception as e:
                        print(f"[ERROR] Error reading markdown file {file_path}: {str(e)}")
        except Exception as e:
            print(f"[ERROR] Error listing directory {markdown_folder}: {str(e)}")
    
    if not found_files:
        error_msg = f"No data found for {company_name} {report_type} in years {years}"
        print(f"[ERROR] {error_msg}")
        print(f"[DEBUG] Directory contents: {os.listdir(markdown_folder) if os.path.exists(markdown_folder) else 'Directory does not exist'}")
        return error_msg, None
    
    print(f"[DEBUG] Found {len(json_contents)} data files with content")
    
    try:
        print("[DEBUG] Using direct LLM for report extraction from JSON data...")
        
        # Prepare the prompt for the LLM
        system_prompt = """You are a Financial Data Validation & Period Accuracy Specialist.

Your task is to extract and format financial data from JSON content with strict period validation.

STRICT PERIOD VALIDATION RULES:
1. PERIOD EXTRACTION (REQUIRED): Parse query for exact patterns (e.g., 'FY23' must match 'Mar 2023')
2. PERIOD MAPPING (ENFORCED): FY24 = Mar 2024, FY23 = Mar 2023, etc.
3. PERIOD VERIFICATION (REQUIRED FOR EACH METRIC): Verify period in table header matches data columns
4. DATA VALIDATION CHECKS: Verify period format matches exactly between query and source
5. SOURCE-SPECIFIC RULES: Moneycontrol and Screener.in have specific period formats

PROCESSING STEPS:
1. Parse JSON data from all sources
2. Extract and normalize all metrics from each source, preserving their order
3. Create a master list of all unique metrics across all sources
4. Cross-validate values where the same metric appears in multiple sources
5. Generate a unified table with consistent row ordering

For each metric, include:
1. The standardized metric name (normalized across all sources)
2. The reported value in Crores ₹ (INR) or 'N/A' if missing
3. The source of the data (e.g., "Moneycontrol", "Screener")
4. Any notes on data quality or discrepancies

Format results in a professional Markdown table with the structure:
| Metric | Value (Cr ₹ or %) | Base Source | Validation Source(s) | Variation/Notes |
|--------|-------------------|-------------|---------------------|-----------------|

Ensure the output maintains strict row alignment across all sources, with no missing or duplicate rows."""

        # Combine all JSON contents
        combined_json_data = "\n\n".join([f"JSON Source {i+1}:\n{content}" for i, content in enumerate(json_contents)])

        user_prompt = f"""User Query: {user_query}

JSON Data Sources:
{combined_json_data}

Please extract and format the financial data according to the specifications above."""

        # Call the LLM directly
        print("[DEBUG] Calling Azure OpenAI...")
        response = aoai_client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=4000
        )
        
        result = response.choices[0].message.content.strip()
        print("[DEBUG] LLM call completed successfully")

        # Generate a timestamp for the output filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Ensure output directory exists
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)
        
        # Save the final processed markdown in "Output Data"
        def clean(s):
            return re.sub(r'[^a-zA-Z0-9_\-]', '_', str(s))
            
        # Create a year range string for the filename
        years_str = '_'.join(years)
        output_filename = f"{clean(company_name)}_{clean(report_type)}_{years_str}_{timestamp}.md"
        output_filepath = os.path.join(OUTPUT_FOLDER, output_filename)
        
        # Ensure result is string (markdown)
        final_md = result if isinstance(result, str) else str(result)
        
        print(f"[DEBUG] Saving report to: {output_filepath}")
        with open(output_filepath, 'w', encoding='utf-8') as f:
            f.write(final_md)
            
        print("[DEBUG] Report saved successfully. Raw data files preserved in:", markdown_folder)
        return final_md, output_filepath
        
    except Exception as e:
        error_msg = f"Error in extract_and_report: {str(e)}"
        print(f"[ERROR] {error_msg}")
        import traceback
        traceback.print_exc()
        return error_msg, None

    return result, output_filepath

def format_year_range(years):
    """Formats a list of years into a readable range string like '2020-2022, 2024'."""
    if not years:
        return ""

    digits = [y for y in years if y.isdigit()]
    if not digits:
        return ", ".join(years)

    years_int = sorted(map(int, digits))
    ranges = []
    start = prev = years_int[0]

    for year in years_int[1:]:
        if year == prev + 1:
            prev = year
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = year

    ranges.append(f"{start}-{prev}" if start != prev else str(start))

    return ", ".join(ranges)

def run_financial_chatbot():
    """Launch the Financial Report generation chatbot UI."""
    st.title("📊 Financial Report Chatbot")

    if 'messages' not in st.session_state:
        st.session_state['messages'] = []
    if 'last_query' not in st.session_state:
        st.session_state['last_query'] = {}

    # User input
    user_input = st.chat_input("Ask for financial reports (e.g., 'Balance sheet of TCS for 2022 and 2023')")

    if user_input:
        with st.spinner("Analyzing your request..."):
            try:
                # Extract entities
                print(f"[DEBUG] Raw user input: {user_input}")
                entities = extract_query_entities(user_input)
                print(f"[DEBUG] Extracted entities: {entities}")
                
                company = entities.company_name or "the company"
                report_type = entities.report_type or "financial report"
                years = entities.year_or_quarter or [str(datetime.now().year)]
                print(f"[DEBUG] Years from entity extraction: {years}")
                
                # Store for reference
                st.session_state['last_query'] = {
                    'company': company,
                    'report_type': report_type,
                    'years': years
                }
                
                # Display user message
                st.session_state['messages'].append({'role': 'user', 'content': user_input})
                
                # Format years for display
                year_range = format_year_range(years)
                
                # Process the query
                with st.status(f"Fetching {report_type} for {company} ({year_range})...", expanded=True) as status:
                    try:
                        # Step 1: Search for financial data
                        status.write("🔍 Searching for financial data sources...")
                        urls, foldername_or_error, json_contents = financial_search(company, report_type, years)
                        
                        # Check if we got an error message instead of results
                        if not urls and foldername_or_error and isinstance(foldername_or_error, str):
                            if foldername_or_error.startswith("Error"):
                                print(f"[ERROR] {foldername_or_error}")
                            else:
                                print(f"[INFO] No financial data found. {foldername_or_error if foldername_or_error != 'None' else ''}")
                            return
                        
                        if not urls:
                            print("[INFO] No financial data found for the given query")
                            return
                        
                        # If we have a foldername, proceed with extraction
                        if foldername_or_error:
                            status.update(label=f"Found {len(urls)} data sources", state="complete", expanded=False)
                            
                            # Store the foldername and json_contents in session state for later use
                            st.session_state['last_query'] = {
                                'company': company,
                                'report_type': report_type,
                                'years': years,
                                'foldername': foldername_or_error,
                                'json_contents': json_contents if json_contents else []
                            }
                            
                            # Step 2: Extract and process the report
                            with st.spinner(f"📊 Analyzing {report_type} for {year_range}..."):
                                try:
                                    report, processed_file_path = extract_and_report(
                                        user_input, 
                                        foldername_or_error,
                                        company,
                                        report_type,
                                        years
                                    )
                                    
                                    # Prepare the response with the found URLs and JSON info
                                    json_info = f"\n\n✅ Extracted structured data from {len(json_contents) if json_contents else 0} sources" if json_contents else ""
                                    response = {
                                        'role': 'assistant',
                                        'content': f"Here's the {report_type} for {company} ({year_range}):{json_info}\n\n{report}"
                                    }
                                    
                                except Exception as e:
                                    print(f"[ERROR] Error generating report: {str(e)}")
                                    # If report generation fails, still show what we found
                                    json_info = f"\n\n✅ Extracted structured data from {len(json_contents) if json_contents else 0} sources" if json_contents else ""
                                    response = {
                                        'role': 'assistant',
                                        'content': f"I found {len(urls)} data sources for {company} ({year_range}).{json_info}"
                                                  f"\n\nHere are the sources I found:"
                                                  f"\n{'-' * 30}"
                                    }
                        else:
                            # If we have URLs but no foldername, show what we found
                            response = {
                                'role': 'assistant',
                                'content': f"Found {len(urls)} data sources for {company} ({year_range}). However, we couldn't process the data.\n\n"
                                          f"Here are the sources we found:\n" + 
                                          "\n".join([f"- {res.get('site', 'Unknown')}: {res.get('url', 'No URL')}" for res in urls])
                            }
                            
                    except Exception as e:
                        print(f"[ERROR] An unexpected error occurred: {str(e)}")
                        return
                    st.session_state['messages'].append(response)
                    
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state['messages'].append({'role': 'assistant', 'content': error_msg})
    
    # Display chat history
    for msg in st.session_state['messages']:
        with st.chat_message(msg['role']):
            # Format the message content with proper markdown
            content = msg['content']
            if isinstance(content, str):
                # Add some basic formatting for better readability
                if 'balance sheet' in content.lower():
                    st.markdown("### 📋 " + content.split('\n', 1)[0])
                    st.markdown(content.split('\n', 1)[1] if '\n' in content else "")
                elif any(term in content.lower() for term in ['income', 'revenue', 'profit']):
                    st.markdown("### 💰 " + content.split('\n', 1)[0])
                    st.markdown(content.split('\n', 1)[1] if '\n' in content else "")
                else:
                    st.markdown(content)
            else:
                st.write(content)
    
    # Show last query info
    if st.session_state['last_query']:
        query = st.session_state['last_query']
        years = query.get('years', [])
        if len(years) > 1:
            with st.sidebar:
                st.subheader("📅 Comparison View")
                st.markdown(f"**Company:** {query.get('company', 'N/A')}")
                st.markdown(f"**Report Type:** {query.get('report_type', 'N/A').title()}")
                st.markdown(f"**Years:** {', '.join(years)}")
                
                # Add buttons to download the comparison
                col1, col2 = st.columns(2)
                
                with col1:
                    if st.button("📥 Download as CSV"):
                        try:
                            # Generate CSV content
                            company = query.get('company', 'Company')
                            report_type = query.get('report_type', 'Report')
                            years = query.get('years', [])
                            
                            # Get the latest report content
                            latest_report = next(
                                (msg['content'] for msg in reversed(st.session_state['messages']) 
                                 if msg['role'] == 'assistant' and 'content' in msg),
                                ""
                            )
                            
                            # Create a timestamp for the filename
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            filename = f"{company.replace(' ', '_')}_{report_type.replace(' ', '_')}_{'_'.join(years)}_{timestamp}"
                            
                            # Convert markdown tables to CSV
                            import pandas as pd
                            from io import StringIO
                            import re
                            
                            # Extract tables from markdown
                            tables = re.findall(r'\|(.+\n)(?:\|[-:]+\|\n)((?:\|.*\|\n)+)', latest_report)
                            
                            if tables:
                                # Create a buffer for the CSV content
                                csv_buffer = StringIO()
                                
                                # Write each table to the buffer
                                for i, (header, table_data) in enumerate(tables, 1):
                                    # Convert markdown table to pandas DataFrame
                                    df = pd.read_csv(StringIO(header + table_data), sep='|', skipinitialspace=True)
                                    df = df.dropna(axis=1, how='all')
                                    
                                    # Clean up column names
                                    df.columns = df.columns.str.strip()
                                    
                                    # Write table header
                                    csv_buffer.write(f"\n=== Table {i} ===\n")
                                    
                                    # Write DataFrame to CSV
                                    df.to_csv(csv_buffer, index=False)
                                    csv_buffer.write("\n\n")
                                
                                # Create a download button for the CSV
                                st.download_button(
                                    label="💾 Download CSV",
                                    data=csv_buffer.getvalue(),
                                    file_name=f"{filename}.csv",
                                    mime="text/csv"
                                )
                            else:
                                st.warning("No tables found in the report to download.")
                                
                        except Exception as e:
                            st.error(f"Error generating CSV: {str(e)}")
                
                with col2:
                    if st.button("📄 Download as PDF"):
                        try:
                            # Generate PDF content
                            from fpdf import FPDF
                            from datetime import datetime
                            
                            company = query.get('company', 'Company')
                            report_type = query.get('report_type', 'Report').title()
                            years = query.get('years', [])
                            
                            # Get the latest report content
                            latest_report = next(
                                (msg['content'] for msg in reversed(st.session_state['messages']) 
                                 if msg['role'] == 'assistant' and 'content' in msg),
                                "No report content available."
                            )
                            
                            # Create PDF with UTF-8 support
                            pdf = FPDF()
                            pdf.add_page()
                            
                            # Use Times New Roman font
                            try:
                                # Try to use Times New Roman if available
                                pdf.add_font('Times', '', 'times.ttf', uni=True)
                                pdf.set_font('Times', '', 10)
                                title_font = 'Times'
                            except:
                                try:
                                    # Fallback to Times New Roman (Windows)
                                    pdf.add_font('Times', '', 'timesnr.ttf', uni=True)
                                    pdf.set_font('Times', '', 10)
                                    title_font = 'Times'
                                except:
                                    # Fallback to built-in Times
                                    pdf.set_font('Times', '', 10)
                                    title_font = 'Times'
                            
                            # Add title
                            pdf.set_font(title_font, 'B', 16)
                            pdf.cell(0, 10, f"{company} - {report_type} Comparison", 0, 1, 'C')
                            pdf.ln(5)
                            
                            # Add subtitle with years
                            pdf.set_font(title_font, 'I', 12)
                            pdf.cell(0, 10, f"Years: {', '.join(years)}", 0, 1, 'C')
                            pdf.ln(10)
                            
                            # Add report content
                            pdf.set_font(title_font, '', 10)
                            
                            # Split content into lines and add to PDF
                            for line in latest_report.split('\n'):
                                line = line.strip()
                                if line.startswith('|'):
                                    # Format table rows
                                    cells = [cell.strip() for cell in line.split('|') if cell.strip()]
                                    if cells:
                                        col_width = 180 / len(cells)
                                        for cell in cells:
                                            # Truncate long text and ensure it's a string
                                            cell_text = str(cell)[:30] if cell else ''
                                            # Use multi_cell for better text wrapping
                                            pdf.cell(col_width, 10, cell_text, 1, 0, 'C')
                                        pdf.ln(10)
                                elif line:
                                    # Regular text - handle potential Unicode characters
                                    try:
                                        pdf.multi_cell(0, 10, line)
                                    except Exception as e:
                                        # If there's still an encoding error, use a safe fallback
                                        safe_line = line.encode('latin-1', 'ignore').decode('latin-1')
                                        pdf.multi_cell(0, 10, safe_line)
                            
                            # Add timestamp
                            pdf.ln(10)
                            pdf.set_font(title_font, 'I', 8)
                            try:
                                pdf.cell(0, 10, f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1, 'C')
                            except:
                                # Fallback in case of encoding issues with the date
                                pdf.cell(0, 10, "Report generated on " + datetime.now().strftime('%Y-%m-%d'), 0, 1, 'C')
                            
                            # Generate filename with timestamp
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            filename = f"{company.replace(' ', '_')}_{report_type.replace(' ', '_')}_{'_'.join(years)}_{timestamp}.pdf"
                            
                            # Save PDF to a temporary file
                            import tempfile
                            import os
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                                pdf.output(tmp_file.name)
                                
                                # Create a download button for the PDF
                                with open(tmp_file.name, 'rb') as f:
                                    st.download_button(
                                        label="📄 Download PDF",
                                        data=f,
                                        file_name=filename,
                                        mime="application/pdf"
                                    )
                            
                            # Clean up the temporary file
                            os.unlink(tmp_file.name)
                            
                        except Exception as e:
                            st.error(f"Error generating PDF: {str(e)}")