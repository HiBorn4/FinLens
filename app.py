import streamlit as st
from dotenv import load_dotenv
from financial_chatbot import run_financial_chatbot

load_dotenv()

st.set_page_config(
    page_title="FinLens - AI Financial Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1117 0%, #161B22 100%);
    border-right: 1px solid #21262D;
}

.finlens-header {
    background: linear-gradient(135deg, #0D1117 0%, #161B22 50%, #0D1117 100%);
    border: 1px solid #21262D;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.finlens-header::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(ellipse at center, rgba(0,212,170,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.finlens-title {
    font-size: 2.4rem; font-weight: 700;
    background: linear-gradient(90deg, #00D4AA, #00A8CC, #7B8FF8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0; line-height: 1.2;
}
.finlens-subtitle { color: #8B949E; font-size: 1rem; margin-top: 0.4rem; }
.badge-row { display: flex; gap: 0.6rem; margin-top: 1rem; flex-wrap: wrap; }
.badge {
    background: rgba(0,212,170,0.12); border: 1px solid rgba(0,212,170,0.3);
    border-radius: 20px; padding: 0.25rem 0.75rem;
    font-size: 0.75rem; font-weight: 500; color: #00D4AA;
}
.badge.blue { background: rgba(0,168,204,0.12); border-color: rgba(0,168,204,0.3); color: #00A8CC; }
.badge.purple { background: rgba(123,143,248,0.12); border-color: rgba(123,143,248,0.3); color: #7B8FF8; }

[data-testid="stChatMessage"] {
    background: #161B22 !important; border: 1px solid #21262D !important;
    border-radius: 12px !important; padding: 1rem !important; margin-bottom: 0.75rem !important;
}
hr { border-color: #21262D !important; }
th { background: #21262D; color: #00D4AA; padding: 0.6rem 1rem; }
td { padding: 0.55rem 1rem; border-bottom: 1px solid #21262D; }
tr:hover td { background: rgba(0,212,170,0.04); }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0 1.5rem">
        <div style="font-size:2.5rem">📊</div>
        <div style="font-size:1.2rem;font-weight:700;color:#00D4AA">FinLens</div>
        <div style="font-size:0.75rem;color:#8B949E">AI Financial Intelligence</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**⚡ How It Works**")
    st.markdown("""
1. 🧠 **NLP** parses company, report & year  
2. 🔍 **Serper** searches Moneycontrol & Screener  
3. 🕷️ **Firecrawl** scrapes & structures data  
4. 📊 **GPT-4** validates & formats report  
5. 💾 Export as **CSV** or **PDF**""")
    st.markdown("---")
    st.markdown("**💡 Try These Queries**")
    examples = [
        "Balance sheet of TCS for 2022 and 2023",
        "Infosys cash flow for FY22–FY24",
        "P&L of Reliance Industries for 2023",
        "Shareholding of HDFC Bank 2024",
    ]
    for ex in examples:
        st.code(ex, language=None)
    st.markdown("---")
    st.markdown("**📁 Supported Reports**")
    for r in ["Balance Sheet","Profit & Loss","Cash Flow","Shareholding Pattern","Financial Ratios"]:
        st.markdown(f"✅ {r}")
    st.markdown("---")
    st.markdown('<div style="font-size:0.72rem;color:#8B949E;text-align:center">Built with Azure OpenAI · Firecrawl · Serper<br><a href="https://github.com/yourusername/finlens" style="color:#00D4AA">GitHub</a></div>', unsafe_allow_html=True)

st.markdown("""
<div class="finlens-header">
    <div class="finlens-title">📊 FinLens</div>
    <div class="finlens-subtitle">AI-powered financial report extraction & analysis for Indian equities</div>
    <div class="badge-row">
        <span class="badge">Azure OpenAI GPT-4</span>
        <span class="badge blue">Firecrawl Scraping</span>
        <span class="badge purple">Serper Web Search</span>
        <span class="badge">NSE / BSE Listed</span>
        <span class="badge blue">CSV & PDF Export</span>
    </div>
</div>
""", unsafe_allow_html=True)

run_financial_chatbot()
