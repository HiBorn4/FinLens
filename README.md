<div align="center">

# 📊 FinLens
### AI-Powered Financial Intelligence for Indian Equities

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Azure OpenAI](https://img.shields.io/badge/Azure_OpenAI-GPT--4-0089D6?style=flat-square&logo=microsoft-azure&logoColor=white)](https://azure.microsoft.com/en-us/products/ai-services/openai-service)
[![License](https://img.shields.io/badge/License-MIT-00D4AA?style=flat-square)](LICENSE)

**Ask in plain English. Get a validated financial report in seconds.**

*Balance sheet of TCS for 2022 and 2023* → multi-source scraping → GPT-4 cross-validation → formatted table → CSV / PDF export

[Demo](#demo) · [Architecture](#architecture) · [Setup](#setup) · [Usage](#usage) · [Screenshots](#screenshots)

---

<!-- 📸 SCREENSHOT PLACEHOLDER - Hero GIF -->
<!-- Replace the block below with your actual screen recording -->
<!-- Recommended: 1280×720, 30fps, GIF or MP4, showing a full query-to-report flow -->
<!--
![FinLens Demo](docs/screenshots/demo.gif)
-->
> **📹 Demo coming soon** - see [Screenshots & Recording Guide](#screenshots) below for what to capture.

</div>

---

## What is FinLens?

FinLens is a conversational AI agent that turns plain-English financial questions into structured, validated reports for NSE/BSE-listed companies. You type a query; it searches the web, scrapes financial portals, cross-validates the numbers with GPT-4, and returns a clean markdown table - with one-click CSV and PDF export.

It was built to solve a real frustration: pulling multi-year consolidated financials from Moneycontrol or Screener.in requires navigating multiple pages, copying tables manually, and reconciling inconsistent formats. FinLens automates that entire pipeline.

---

## Architecture

![FinLens Architecture](docs/architecture.svg)

| Layer | Component | Role |
|---|---|---|
| **NLP** | Azure OpenAI GPT-4 | Extracts company name, report type, and year(s) from free-text query |
| **Search** | Serper API | Finds the best consolidated report URLs from Moneycontrol & Screener.in |
| **Scrape** | Firecrawl | Converts financial pages to structured JSON - tables, figures, headings |
| **Validate** | Azure OpenAI GPT-4 | Cross-validates values across sources, normalises periods, flags discrepancies |
| **UI** | Streamlit | Dark-themed chat interface with sidebar history and download buttons |

### Data flow

```
User query
    │
    ▼
Entity extraction  (company · report type · fiscal year)
    │
    ├──▶  Serper search  ──▶  best URL per source
    │
    └──▶  Firecrawl scrape  ──▶  JSON data files
                │
                ▼
        GPT-4 report generation
        (cross-validate · normalise · format)
                │
         ┌──────┴──────┐
         ▼             ▼
    Streamlit UI    Output Data/
    (chat + table)  (.md · CSV · PDF)
```

---

## Features

- **Conversational interface** - ask in natural language, no form-filling
- **Multi-year comparison** - `FY22–FY24` or `2020, 2022, 2024` both work
- **Multi-source validation** - scrapes Moneycontrol *and* Screener.in, GPT-4 cross-checks them
- **Async scraping** - both sources fetched concurrently via `asyncio` + `aiohttp`
- **Fiscal year parsing** - understands `FY23`, `2023`, `Mar 2023`, year ranges
- **One-click export** - download as CSV or PDF directly from the sidebar
- **Dark-mode UI** - GitHub-inspired dark theme, portfolio-ready

### Supported report types

| Report | Example query |
|---|---|
| Balance Sheet | `"Balance sheet of Infosys for 2022 and 2023"` |
| Profit & Loss | `"P&L of Reliance for FY22–FY24"` |
| Cash Flow | `"Cash flow statement of Wipro 2023"` |
| Financial Ratios | `"Ratios of HDFC Bank for 2023"` |
| Shareholding Pattern | `"Shareholding pattern of TCS 2024"` |

---

<!-- ## Screenshots

> **📸 Capture guide** - follow this when recording your demo. Each screenshot/clip below has a label; use it as the filename.

### 1. Hero demo - full query to report (`demo.gif`)

**What to capture:** Record a full end-to-end flow in one take.
1. Type: *"Balance sheet of TCS for 2022 and 2023"*
2. Show the status spinner (`🔍 Searching...` → `📊 Analysing...`)
3. Scroll through the formatted markdown table output
4. Click **Download as CSV** in the sidebar

**Tool:** [Kap](https://getkap.co/) (macOS, free) · [ScreenToGif](https://www.screentogif.com/) (Windows, free) · [Peek](https://github.com/phw/peek) (Linux, free)  
**Settings:** 1280×720, 15–20fps, GIF or MP4  
**Placement in README:** Replace the placeholder block in the header above.

```markdown
![FinLens Demo](docs/screenshots/demo.gif)
```

---

### 2. Chat interface - clean state (`chat_clean.png`)

**What to capture:** The app freshly loaded - show the dark header banner, badge row, sidebar with example queries, and the empty chat input.  
**Placement:**

<!-- 📸 PLACEHOLDER -->
<!--
<img src="docs/screenshots/chat_clean.png" alt="FinLens chat interface" width="100%"/>
-->

```markdown
![Chat interface](docs/screenshots/chat_clean.png)
```

--- -->

### 3. Report output - formatted table (`report_output.png`)

**What to capture:** A completed response showing the GPT-4 formatted markdown table (balance sheet or P&L works best - lots of rows).  
**Tip:** Use a company with well-known numbers like TCS or Infosys so the table looks credible.  
**Placement:**

<!-- 📸 PLACEHOLDER -->
<!--
<img src="docs/screenshots/report_output.png" alt="Financial report output" width="100%"/>
-->

```markdown
![Report output](docs/screenshots/report_output.png)
```

---

### 4. Multi-year comparison + sidebar (`multi_year.png`)

**What to capture:** A query with 3+ years (e.g. `FY22–FY24`) with the sidebar **Comparison View** section visible - showing company, report type, year list, and the Download buttons.  
**Placement:**

<!-- 📸 PLACEHOLDER -->
<!--
<img src="docs/screenshots/multi_year.png" alt="Multi-year comparison view" width="100%"/>
-->

```markdown
![Multi-year comparison](docs/screenshots/multi_year.png)
```

---

### 5. Architecture diagram (`architecture.svg`)

Already included at `docs/architecture.svg` - rendered above. No action needed.

---

## Setup

### Prerequisites

- Python 3.10+
- [Azure OpenAI](https://azure.microsoft.com/en-us/products/ai-services/openai-service) resource with a GPT-4 deployment
- [Serper API](https://serper.dev) key (free tier: 2,500 queries/month)
- [Firecrawl API](https://firecrawl.dev) key (free tier: 500 pages/month)

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/hiborn4/FinLens.git
cd finlens

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# → Edit .env and fill in your API keys
```

### Environment variables

```env
# Azure OpenAI
AZURE_API_KEY=your_azure_openai_api_key
AZURE_API_BASE=https://your-resource.openai.azure.com/
AZURE_API_VERSION=2024-02-15-preview
AZURE_DEPLOYMENT_NAME=your_gpt4_deployment_name

# Serper (Google Search)
SERPER_API_KEY=your_serper_api_key

# Firecrawl (Web Scraping)
FIRECRAWL_API_KEY=your_firecrawl_api_key
```

### Run

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Usage

Type any of the following into the chat input:

```
Balance sheet of TCS for 2022 and 2023
Infosys P&L for FY22, FY23, FY24
Cash flow of Wipro 2021–2023
Shareholding pattern of HDFC Bank 2024
Financial ratios of Reliance Industries for 2023
```

FinLens will:
1. Parse the company, report type, and year(s) from your message
2. Search Moneycontrol and Screener.in for the relevant consolidated report pages
3. Scrape and structure the data from each source
4. Cross-validate and format a clean report with GPT-4
5. Display the result as a markdown table in the chat

Use **Download as CSV** or **Download as PDF** in the sidebar to export.

---

## Project structure

```
finlens/
├── app.py                    # Streamlit entry point - UI config & layout
├── financial_chatbot.py      # Core pipeline - search, scrape, extract, report
├── entity_extract.py         # NLP entity extraction via Azure OpenAI
├── firecrawl_tool.py         # Firecrawl scraping + GPT-4 JSON cleaning
├── financial_QnA_chatbot.py  # QnA module (extended / experimental)
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
├── .gitignore
├── .streamlit/
│   └── config.toml           # Dark theme config
└── docs/
    ├── architecture.svg      # System architecture diagram
    └── screenshots/          # Add your captures here
        ├── demo.gif
        ├── chat_clean.png
        ├── report_output.png
        └── multi_year.png
```

---

## Tech stack

| Tool | Purpose |
|---|---|
| [Streamlit](https://streamlit.io) | Web UI framework |
| [Azure OpenAI](https://azure.microsoft.com/en-us/products/ai-services/openai-service) | GPT-4 for NLP, URL selection, report generation |
| [Firecrawl](https://firecrawl.dev) | Structured web scraping |
| [Serper API](https://serper.dev) | Google Search API |
| [aiohttp](https://docs.aiohttp.org) | Async HTTP for concurrent scraping |
| [Pydantic](https://docs.pydantic.dev) | Data validation & entity models |
| [fpdf2](https://py-fpdf.readthedocs.io) | PDF generation |
| [pandas](https://pandas.pydata.org) | CSV export & table handling |

---

## Deployment

> Deployment is optional - FinLens works great as a local tool. If you want to share it publicly, here are the best free options.

### Streamlit Community Cloud ⭐ Recommended

The simplest free deployment - zero configuration, auto-deploys from GitHub.

1. Push your repo to GitHub (ensure `.env` is in `.gitignore`)
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Select your repo, set **Main file** to `app.py`
4. Add your secrets under **Advanced settings → Secrets** (same format as `.env`)
5. Click **Deploy**

Your app will be live at `https://your-app-name.streamlit.app`.

### Railway / Render

Both offer free tiers and work well for Streamlit. Set environment variables in the platform dashboard. Dockerfile not required - they auto-detect Python apps.

---

## Limitations & known issues

- **Rate limits** - Serper free tier caps at 2,500 searches/month; Firecrawl at 500 pages/month
- **Source availability** - some report types or older years may not appear on Moneycontrol/Screener
- **Azure OpenAI region** - ensure your deployment region supports the API version in `.env.example`
- **PDF encoding** - special characters in company names may fall back to latin-1 encoding in PDF export
- **Async on Windows** - if you see `asyncio` event loop errors on Windows, upgrade to Python 3.12+

---

## Roadmap

- [ ] Add NSE/BSE direct API integration for real-time data
- [ ] Support quarterly results (Q1/Q2/Q3/Q4)
- [ ] Add interactive charts (revenue trend, margin analysis) via Plotly
- [ ] Vector store for caching scraped reports and reducing API calls
- [ ] Support for international exchanges (NYSE, LSE)

---

## Contributing

Pull requests are welcome. For major changes, please open an issue first.

```bash
git checkout -b feature/your-feature
git commit -m "feat: your feature description"
git push origin feature/your-feature
```

---

## License

[MIT](LICENSE) - free to use, modify, and distribute.

---

<div align="center">

Built with ☕ and curiosity · [Connect on LinkedIn](https://linkedin.com/in/aryan-shirke) · [Portfolio](https://aryanshirke.com)

</div>
