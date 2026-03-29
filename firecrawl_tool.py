import os
import re
from firecrawl import FirecrawlApp
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables
load_dotenv()

# Initialize Firecrawl app with API key
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
firecrawlapp = FirecrawlApp(api_key=FIRECRAWL_API_KEY)

AZURE_OPENAI_API_DEPLOYMENT_NAME = os.getenv("AZURE_DEPLOYMENT_NAME")
# Initialize Azure OpenAI client
aoai_client = AzureOpenAI(
    api_key=os.getenv("AZURE_API_KEY"),
    azure_endpoint=os.getenv("AZURE_API_BASE"),
    api_version=os.getenv("AZURE_API_VERSION")
)

def clean_url(url: str) -> str:
    if not url:
        return url
    cleaned_url = re.sub(r'(\d+)$', '', url)
    cleaned_url = re.sub(r'/\d+$', '', cleaned_url).rstrip('/')
    print(f"[DEBUG] URL cleaned: {url} -> {cleaned_url}")
    return cleaned_url

def clean_with_azure_openai(content: str, content_type: str) -> str:
    """
    Clean and extract structured data from the scraped content using Azure OpenAI.
    
    Args:
        content (str): The content to be cleaned and extracted
        content_type (str): Type of content (e.g., 'balance_sheet', 'cash_flow')
        
    Returns:
        str: JSON string containing extracted financial data
    """
    try:
        # Define the system message to extract structured data
        system_message = {
            "role": "system",
            "content": f"""You are a financial data extraction specialist. Your task is to extract structured financial data from {content_type} information and convert it to a specific JSON format.

IMPORTANT INSTRUCTIONS:
1. Extract ALL tables, financial figures, and structured data
2. Convert everything to the EXACT JSON format specified below
3. Preserve all numerical values and their context
4. Remove any irrelevant text, ads, or navigation elements
5. Ensure all numbers are preserved exactly as they appear
6. Group data by years/periods (2024, 2023, 2022, etc. or Mar 2024, Mar 2023, etc.)

REQUIRED JSON STRUCTURE:
{{
    "company_name": "extract_company_name_from_content",
    "report_type": "{content_type}",
    "period": "extract_report_period_from_content",
    "data": {{
        "2025": [
            {{"item": "description", "value": "amount"}},
            {{"item": "description2", "value": "amount2"}}
        ],
        "2024": [
            {{"item": "description", "value": "amount"}},
            {{"item": "description2", "value": "amount2"}}
        ],
        "2023": [
            {{"item": "description", "value": "amount"}},
            {{"item": "description2", "value": "amount2"}}
        ],
        "2022": [
            {{"item": "description", "value": "amount"}},
            {{"item": "description2", "value": "amount2"}}
        ],
        "2021": [
            {{"item": "description", "value": "amount"}},
            {{"item": "description2", "value": "amount2"}}
        ],
        ...
    }}
}}

ALTERNATIVE PERIOD FORMATS (use what appears in the content):
- "Mar 2024", "Mar 2023", "Mar 2022"
- "Q1 2024", "Q2 2024", "Q3 2024", "Q4 2024"
- "FY 2024", "FY 2023", "FY 2022"

For each year/period, create an array of objects where each object represents a financial item with:
- "item": The name/description of the financial item
- "value": The numerical value or amount

Return ONLY valid JSON. Do not include any markdown formatting or explanatory text."""
        }
        
        response = aoai_client.chat.completions.create(
            model=AZURE_OPENAI_API_DEPLOYMENT_NAME,
            messages=[
                system_message,
                {"role": "user", "content": content}

            ],
            temperature=0.1,
            max_tokens=8000
        )
        
        extracted_json = response.choices[0].message.content.strip()
        
        # Validate that the response is valid JSON
        try:
            import json
            json.loads(extracted_json)
            print(f"[DEBUG] Successfully extracted JSON data (length: {len(extracted_json)} chars)")
            return extracted_json
        except json.JSONDecodeError as e:
            print(f"[WARNING] LLM response is not valid JSON: {e}")
            print(f"[DEBUG] Raw LLM response: {extracted_json[:500]}...")
            # Return a basic JSON structure with the original content as fallback
            fallback_json = {
                "company_name": "unknown",
                "report_type": content_type,
                "period": "unknown",
                "data": {},
                "extraction_status": "failed_to_parse",
                "original_content_length": len(content),
                "raw_content": content[:1000] + "..." if len(content) > 1000 else content
            }
            return json.dumps(fallback_json, indent=2)
        
    except Exception as e:
        print(f"⚠️ Error extracting data with Azure OpenAI: {str(e)}")
        # Return a basic JSON structure with the original content as fallback
        try:
            import json
            fallback_json = {
                "metadata": {
                    "report_type": content_type,
                    "extraction_status": "error",
                    "error_message": str(e),
                    "original_content_length": len(content)
                },
                "raw_content": content[:1000] + "..." if len(content) > 1000 else content
            }
            return json.dumps(fallback_json, indent=2)
        except:
            return content  # Return original content if JSON creation fails

def scrape_and_save_data(url: str, company_name: str, report_type: str, website_name: str, year: str = None):
    """
    Scrapes the given URL and saves the extracted JSON data into
    markdowns/reporttype_company_year/ folder.

    Args:
        url (str): The URL to scrape.
        company_name (str): Clean company name for file/folder naming.
        report_type (str): Financial report type (e.g., balance_sheet, cash_flow).
        website_name (str): Website short name (e.g., moneycontrol, screener).
        year (str, optional): Year/quarter for folder naming.
        
    Returns:
        tuple: (foldername, json_content) where:
            - foldername: Path to the folder where data was saved, or None if failed
            - json_content: JSON content if available, or None
    """
    # Initialize foldername and json_content to None
    foldername = None
    json_content = None
    
    try:
        print(f"[DEBUG] Attempting to scrape URL: {url}")
        
        # Clean the URL
        cleaned_url = clean_url(url)
        
        # Scrape the website
        scrape_status = firecrawlapp.scrape_url(
            url=cleaned_url,
            formats=['markdown']
        )
        
        print(f"[DEBUG] Scrape status: {getattr(scrape_status, 'success', 'unknown')}")

        if getattr(scrape_status, 'success', False):
            markdown_content = getattr(scrape_status, 'markdown', '')
            if not markdown_content:
                print(f"[WARNING] No markdown content received from {url}")
                return None, None
                
            print(f"✅ Successfully scraped {url} (content length: {len(markdown_content)} chars)")

            # Try to extract JSON content if available
            try:
                # Check if there's JSON data in the scrape result
                print(f"[DEBUG] Scrape status attributes: {dir(scrape_status)}")
                
                # Manual extraction of data attributes only
                json_content = None
                
                # Try to extract data attributes manually
                try:
                    import json as json_module
                    
                    # Get all attributes that are not functions
                    data_dict = {}
                    for attr_name in dir(scrape_status):
                        if not attr_name.startswith('_') and not callable(getattr(scrape_status, attr_name)):
                            try:
                                attr_value = getattr(scrape_status, attr_name)
                                # Skip None values and functions
                                if attr_value is not None and not callable(attr_value):
                                    data_dict[attr_name] = attr_value
                            except Exception as e:
                                print(f"[DEBUG] Could not get attribute {attr_name}: {e}")
                                continue
                    
                    if data_dict:
                        json_content = json_module.dumps(data_dict, indent=2, default=str)
                        print(f"[DEBUG] Manually extracted data attributes, JSON length: {len(json_content)}")
                        print(f"[DEBUG] Extracted attributes: {list(data_dict.keys())}")
                    else:
                        print(f"[DEBUG] No data attributes found")
                        
                except Exception as e:
                    print(f"[DEBUG] Error in manual extraction: {e}")
                
                # If manual extraction failed, try Pydantic methods with exclusions
                if not json_content:
                    # Try Pydantic v2 method with exclusions
                    if hasattr(scrape_status, 'model_dump'):
                        try:
                            # Exclude function attributes
                            exclude = set()
                            for attr_name in dir(scrape_status):
                                if callable(getattr(scrape_status, attr_name)):
                                    exclude.add(attr_name)
                            
                            dict_data = scrape_status.model_dump(exclude=exclude)
                            json_content = json_module.dumps(dict_data, indent=2, default=str)
                            print(f"[DEBUG] Used model_dump() with exclusions, JSON length: {len(json_content)}")
                        except Exception as e:
                            print(f"[DEBUG] Error calling model_dump() with exclusions: {e}")
                
                # Try Pydantic v1 method with exclusions if v2 failed
                if not json_content and hasattr(scrape_status, 'dict'):
                    try:
                        # Exclude function attributes
                        exclude = set()
                        for attr_name in dir(scrape_status):
                            if callable(getattr(scrape_status, attr_name)):
                                exclude.add(attr_name)
                        
                        dict_data = scrape_status.dict(exclude=exclude)
                        json_content = json_module.dumps(dict_data, indent=2, default=str)
                        print(f"[DEBUG] Used dict() with exclusions, JSON length: {len(json_content)}")
                    except Exception as e:
                        print(f"[DEBUG] Error calling dict() with exclusions: {e}")
                        
                elif hasattr(scrape_status, 'data') and scrape_status.data:
                    json_content = scrape_status.data
                    print(f"[DEBUG] Found data content (length: {len(str(json_content))} chars)")
                    
                if json_content:
                    print(f"[DEBUG] Final JSON content type: {type(json_content)}")
                    if isinstance(json_content, str):
                        print(f"[DEBUG] JSON content preview: {json_content[:200]}...")
                    else:
                        print(f"[DEBUG] JSON content: {json_content}")
                else:
                    print(f"[DEBUG] No JSON content found")
                    
            except Exception as e:
                print(f"[DEBUG] Error extracting JSON content: {str(e)}")
                json_content = None

            # Build clean names
            clean_company = company_name.replace(" ", "_").replace("&", "and").lower()
            clean_report = report_type.replace(" ", "_").replace("&", "and").lower()
            clean_site = website_name.replace(".", "_").lower()
            clean_year = str(year) if year else "unknown"

            # Create the subfolder
            foldername = f"markdowns/{clean_report}_{clean_company}_{clean_year}"
            os.makedirs(foldername, exist_ok=True)

            # Extract structured data from markdown content using Azure OpenAI
            print("🧹 Extracting structured data with Azure OpenAI...")
            try:
                extracted_json = clean_with_azure_openai(markdown_content, report_type)
                
                # Save the extracted JSON data
                json_filename = f"{foldername}/{clean_site}.json"
                with open(json_filename, 'w', encoding='utf-8') as f:
                    f.write(extracted_json)
                print(f"📄 Extracted JSON data saved at: {json_filename}")
                
                # Also save the original markdown for reference
                md_filename = f"{foldername}/{clean_site}.md"
                with open(md_filename, 'w', encoding='utf-8') as f:
                    f.write(markdown_content)
                print(f"📄 Original markdown saved at: {md_filename}")
                
                return foldername, extracted_json
                
            except Exception as e:
                print(f"⚠️ Error during data extraction, saving original content: {str(e)}")
                # Save original markdown as fallback
                md_filename = f"{foldername}/{clean_site}.md"
                with open(md_filename, 'w', encoding='utf-8') as f:
                    f.write(markdown_content)
                print(f"📄 Original markdown saved at: {md_filename}")
                return foldername, None
        else:
            error_msg = getattr(scrape_status, 'error', 'Unknown error')
            print(f"❌ Failed to scrape {url}. Error: {error_msg}")
            return None, None

    except Exception as e:
        print(f"⚠️ An error occurred during scraping {url}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None