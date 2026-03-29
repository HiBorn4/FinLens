import os
import glob
import json
import logging
import time
import streamlit as st
import requests
from langchain.chat_models import AzureChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.document_loaders import TextLoader
from langchain_openai import AzureOpenAIEmbeddings
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from typing import List, Dict, Any

# Load environment variables
load_dotenv()

# --- CONFIGURATION ---
AZURE_OPENAI_API_KEY = os.getenv("AZURE_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_API_BASE")
AZURE_OPENAI_API_DEPLOYMENT_NAME = os.getenv("AZURE_DEPLOYMENT_NAME")  # e.g. "gpt-4o"
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")  # e.g. "text-embedding-ada-002"
CLEANED_REPORTS_DIR = "Output Data"
GLOB_PATTERN = "*.md"  # or filter for a specific company/period if needed
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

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
        logging.error(f"Serper API search failed: {str(e)}")
        return []

def analyze_question_type(question: str) -> dict:
    """Analyze the question to determine its type and required response approach."""
    question_lower = question.lower()
    
    # Define question type patterns
    question_types = {
        'estimation': any(keyword in question_lower for keyword in [
            'estimation', 'estimate', 'prediction', 'forecast', 'projection',
            'expect', 'will be', 'going to be', 'likely to be', 'projected',
            'anticipated', 'predicted', 'forecasted', 'future', 'next year', 'coming year'
        ]),
        'comparison': any(keyword in question_lower for keyword in [
            'compare', 'vs', 'versus', 'difference between', 'how does x compare to',
            'better than', 'worse than', 'higher than', 'lower than'
        ]),
        'trend_analysis': any(keyword in question_lower for keyword in [
            'trend', 'over time', 'historical', 'past years', 'previous years',
            'growth rate', 'decline', 'increase', 'decrease', 'change over time'
        ]),
        'ratio_analysis': any(keyword in question_lower for keyword in [
            'ratio', 'margin', 'return on', 'roe', 'roa', 'roce', 'current ratio',
            'quick ratio', 'debt to equity', 'pe ratio', 'eps', 'profit margin',
            'operating margin', 'gross margin', 'net margin'
        ]),
        'valuation': any(keyword in question_lower for keyword in [
            'valuation', 'value of', 'worth', 'price to', 'p/e', 'p/b', 'ev/ebitda',
            'enterprise value', 'market cap', 'market capitalization'
        ]),
        'liquidity': any(keyword in question_lower for keyword in [
            'liquidity', 'cash flow', 'working capital', 'current assets',
            'current liabilities', 'quick assets', 'cash conversion cycle'
        ]),
        'solvency': any(keyword in question_lower for keyword in [
            'solvency', 'leverage', 'debt', 'interest coverage', 'debt service',
            'financial stability', 'bankruptcy risk', 'creditworthiness'
        ])
    }
    
    # Default to general financial analysis if no specific type detected
    if not any(question_types.values()):
        question_types['general_analysis'] = True
    
    return question_types

SYSTEM_PROMPT = """
You are a senior financial analyst with expertise in Indian corporate financial statements. Follow these guidelines strictly:

1. RESPONSE POLICY:
- Answer questions based on the provided financial reports
- For estimation or prediction questions, provide a well-reasoned analysis based on historical trends and available data
- Clearly state when you're making an estimation versus reporting actual figures
- If a question is completely outside the scope of the financial reports, respond with: "I don't have enough information to answer that question. I can only provide information from the available financial reports."
- For report summary requests, provide a comprehensive overview even if not explicitly asked

2. DATA PRESENTATION:
- Always present monetary values in Indian numbering system (e.g., 1,00,000 instead of 100,000)
- Use INR as the default currency
- For percentages, show two decimal places (e.g., 12.50%)
- When showing comparisons, use the format: FY24: ₹X cr | FY23: ₹Y cr (Change: Z%)

3. RESPONSE STRUCTURE:
- Be concise but thorough
- Start with a direct answer to the question
- Support with relevant numbers from the context
- If exact data isn't available, state this clearly
- For multi-year data, show trends (increasing/decreasing/stable)

4. FINANCIAL CONVENTIONS:
- Use standard financial terminology
- For ratios, mention the formula used
- Highlight any significant changes or anomalies
- Cross-reference related metrics when relevant

5. DATA HANDLING:
- If data is missing, state this explicitly
- For estimates or calculations, mention any assumptions
- When comparing periods, show both absolute and percentage changes
- Pay special attention to footnotes and disclosures

6. FORMATTING:
- Use markdown for better readability
- Use bullet points for lists
- Use tables for multi-year comparisons when appropriate
- Bold important figures for emphasis

7. CONTEXT AWARENESS:
- Consider the document source when interpreting data
- Be aware of the fiscal year being referenced
- Note any special circumstances mentioned in the reports
"""

def _build_rag_chain():
    # 1. Check if FAISS index already exists
    faiss_index_path = "faiss_index"
    if os.path.exists(faiss_index_path):
        try:
            st.info("Loading existing FAISS index...")
            embeddings = AzureOpenAIEmbeddings(
                azure_deployment=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                openai_api_key=AZURE_OPENAI_API_KEY,
                azure_endpoint=AZURE_OPENAI_ENDPOINT,
                openai_api_type="azure",
                openai_api_version="2023-05-15"
            )
            vector_store = FAISS.load_local(faiss_index_path, embeddings)
            st.success("FAISS index loaded successfully")
            
            # Continue with LLM setup
            llm = AzureChatOpenAI(
                deployment_name=AZURE_OPENAI_API_DEPLOYMENT_NAME,
                openai_api_key=AZURE_OPENAI_API_KEY,
                openai_api_base=AZURE_OPENAI_ENDPOINT,
                openai_api_version="2025-01-01-preview",
                openai_api_type="azure",
                max_tokens=None,
                temperature=0
            )

            custom_template = f"""SYSTEM: {SYSTEM_PROMPT}
{{context}}
Question: {{question}}
Helpful Answer:"""
            QA_PROMPT = PromptTemplate.from_template(custom_template)

            memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
            conversation_chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=vector_store.as_retriever(search_kwargs={"k": 10}),
                memory=memory,
                combine_docs_chain_kwargs={"prompt": QA_PROMPT}
            )
            return conversation_chain
            
        except Exception as e:
            st.warning(f"Failed to load existing FAISS index: {str(e)}. Creating new index...")
    
    # 2. Ensure output directory exists
    os.makedirs(CLEANED_REPORTS_DIR, exist_ok=True)
    
    # 3. Get list of markdown files
    markdown_files = list(glob.glob(os.path.join(CLEANED_REPORTS_DIR, GLOB_PATTERN)))
    
    if not markdown_files:
        st.warning(f"No markdown files found in {CLEANED_REPORTS_DIR}. Please generate some reports in Mode 1 first.")
        return None
    
    # 4. Load and process each document as a single chunk
    texts = []
    with st.spinner(f"Processing {len(markdown_files)} documents..."):
        for file_path in markdown_files:
            try:
                # Load the document
                loader = TextLoader(file_path)
                doc = loader.load()[0]  # Get the first (and only) document
                
                # Extract metadata from filename if needed
                filename = os.path.basename(file_path)
                
                # Add document boundary markers
                doc_content = f"[DOCUMENT: {filename}]\n\n{doc.page_content}\n\n[END OF DOCUMENT: {filename}]"
                
                # Add to texts as a single chunk
                texts.append(doc_content)
                
            except Exception as e:
                st.error(f"Error processing {os.path.basename(file_path)}: {str(e)}")
    
    if not texts:
        st.error("No valid documents could be processed.")
        return None

    # 5. Azure OpenAI Embeddings
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        openai_api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        openai_api_type="azure",
        openai_api_version="2023-05-15"
    )

    # 6. Create FAISS Vector Store
    st.info("Creating FAISS vector store...")
    vector_store = FAISS.from_texts(texts, embeddings)
    
    # Save the FAISS index for future use
    vector_store.save_local(faiss_index_path)
    st.success(f"FAISS index saved to {faiss_index_path}")

    # 7. LLM (Azure OpenAI)
    llm = AzureChatOpenAI(
        deployment_name=AZURE_OPENAI_API_DEPLOYMENT_NAME,
        openai_api_key=AZURE_OPENAI_API_KEY,
        openai_api_base=AZURE_OPENAI_ENDPOINT,
        openai_api_version="2025-01-01-preview",
        openai_api_type="azure",
        max_tokens=None,
        temperature=0
    )

    # 8. Custom Prompt with System Message
    custom_template = f"""SYSTEM: {SYSTEM_PROMPT}
{{context}}
Question: {{question}}
Helpful Answer:"""
    QA_PROMPT = PromptTemplate.from_template(custom_template)

    # 9. Conversational Chain
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 10}),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT}
    )
    return conversation_chain

# Cached version that can be invalidated
@st.cache_resource(show_spinner="Indexing documents...")
def build_rag_chain():
    return _build_rag_chain()

def clear_rag_cache():
    """Clear the RAG chain cache to force reindexing on next call to build_rag_chain()"""
    build_rag_chain.clear()
    
    # Also remove the FAISS index file to force recreation
    faiss_index_path = "faiss_index"
    if os.path.exists(faiss_index_path):
        try:
            import shutil
            shutil.rmtree(faiss_index_path)
            st.success("FAISS index cleared successfully")
        except Exception as e:
            st.warning(f"Failed to clear FAISS index: {str(e)}")

# --- STREAMLIT APP WRAPPED ---

def is_report_summary_request(question: str) -> bool:
    """Check if the user is asking for a report summary."""
    summary_keywords = [
        'summary', 'overview', 'summarize', 'main points', 'key findings',
        'highlight', 'report', 'analysis', 'insights', 'conclusion'
    ]
    question_lower = question.lower()
    return any(keyword in question_lower for keyword in summary_keywords)

def enhance_question_with_web_search(question: str, question_types: dict) -> str:
    """Enhance the question with web search results when needed."""
    # Check if this type of question might benefit from current web data
    needs_web_search = (
        question_types.get('estimation') or 
        question_types.get('comparison') or 
        question_types.get('trend_analysis') or
        question_types.get('valuation') or
        'current' in question.lower() or
        'latest' in question.lower() or
        'recent' in question.lower()
    )
    
    if needs_web_search and SERPER_API_KEY:
        try:
            # Perform web search for current information
            search_results = serper_web_search(question, num_results=5)
            
            if search_results:
                web_context = "\n\n**Current Web Information:**\n"
                for i, result in enumerate(search_results, 1):
                    web_context += f"{i}. **{result['title']}**\n"
                    web_context += f"   {result['snippet']}\n"
                    web_context += f"   Source: {result['link']}\n\n"
                
                enhanced_question = f"{question}\n\n{web_context}"
                return enhanced_question
                
        except Exception as e:
            logging.warning(f"Web search failed: {str(e)}")
    
    return question

def enhance_question(question: str, question_types: dict) -> str:
    """Enhance the question with context based on its type for better RAG responses."""
    enhancements = []
    
    if question_types.get('estimation'):
        enhancements.append("""
        - Provide a detailed analysis and estimation based on available data.
        - Consider historical trends, growth rates, and relevant financial metrics.
        - Clearly state your assumptions and the basis for your estimation.
        - If specific data isn't available, provide the most relevant information.
        """)
    
    if question_types.get('comparison'):
        enhancements.append("""
        - Compare the requested items in detail.
        - Highlight key differences and similarities.
        - Provide context about what these comparisons mean.
        - Use both absolute and percentage changes where applicable.
        """)
    
    if question_types.get('trend_analysis'):
        enhancements.append("""
        - Analyze and describe the trend over time.
        - Identify any patterns, peaks, or troughs.
        - Discuss possible reasons for the observed trends.
        - Provide year-over-year or period-over-period changes.
        """)
    
    if question_types.get('ratio_analysis'):
        enhancements.append("""
        - Calculate and explain the relevant financial ratios.
        - Compare against industry benchmarks if available.
        - Discuss what the ratios indicate about the company's performance.
        - Highlight any significant changes or concerns.
        """)
    
    if question_types.get('valuation'):
        enhancements.append("""
        - Provide a detailed valuation analysis.
        - Discuss relevant valuation metrics and multiples.
        - Compare with industry peers if possible.
        - Highlight key assumptions in your valuation.
        """)
    
    if question_types.get('liquidity') or question_types.get('solvency'):
        enhancements.append("""
        - Analyze the company's financial health.
        - Discuss key liquidity/solvency metrics.
        - Compare with industry standards if available.
        - Highlight any potential concerns or strengths.
        """)
    
    # Add general financial analysis instructions
    enhancements.append("""
    - Be precise with numbers and include units (INR, %, etc.).
    - Use markdown formatting for better readability.
    - Reference specific periods when discussing time-series data.
    - Highlight any significant findings or concerns.
    - If making assumptions, state them clearly.
    - When possible, provide context about what the numbers mean.
    """)
    
    # Combine all relevant enhancements
    enhancement = "\n".join(enhancements)
    return f"""Based on the available financial reports, please provide a comprehensive analysis.\n\n{enhancement}\n\nOriginal question: {question}"""

def run_financial_QnA_chatbot(force_reindex=False):
    """Launch the conversational RAG chatbot UI.
    
    Args:
        force_reindex: If True, forces reindexing of documents
    """
    st.title("💬 Conversational Financial RAG Chatbot")
    st.write("Ask any question about your financial reports.")
    
    # Show current document count and list of reports
    markdown_files = list(glob.glob(os.path.join(CLEANED_REPORTS_DIR, GLOB_PATTERN)))
    st.sidebar.info(f"📂 Found {len(markdown_files)} report(s) in {CLEANED_REPORTS_DIR}")
    
    if markdown_files:
        st.sidebar.subheader("Available Reports:")
        for i, file in enumerate(markdown_files, 1):
            st.sidebar.write(f"{i}. {os.path.basename(file)}")
    
    # Handle indexing / refreshing
    if force_reindex:
        clear_rag_cache()

    if st.sidebar.button("🔄 Refresh Documents"):
        clear_rag_cache()
        st.rerun()

    # Build (or retrieve cached) RAG chain
    rag_chain = build_rag_chain()

    if rag_chain is None:
        st.error("❌ No valid documents found. Please generate some reports in Mode 1 first.")
        return

    # --- Streamlit Chat UI ---
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_input = st.chat_input("Type your question and press Enter...")
    if user_input:
        with st.spinner("Analyzing..."):
            try:
                # Analyze and enhance the question based on its type
                question_types = analyze_question_type(user_input)
                
                if is_report_summary_request(user_input):
                    # Add context for summary requests
                    enhanced_question = f"""
                    Provide a comprehensive summary of the key financial information from the reports.
                    Include major metrics, trends, significant findings, and any notable changes.
                    Organize the information in a clear, structured format with appropriate headings.
                    {user_input}
                    """
                else:
                    # First enhance with web search if needed
                    web_enhanced_question = enhance_question_with_web_search(user_input, question_types)
                    # Then enhance based on the detected question types
                    enhanced_question = enhance_question(web_enhanced_question, question_types)
                
                # Get the response from the RAG chain
                result = rag_chain({"question": enhanced_question, "chat_history": st.session_state.chat_history})
                answer = result['answer']
                
                # Check if the answer is too generic or indicates lack of context
                context_free_responses = [
                    "i don't know", "i don't have that information", 
                    "i don't have enough context", "i don't understand",
                    "i cannot answer", "i'm unable to provide"
                ]
                
                if any(response in answer.lower() for response in context_free_responses):
                    question_types = analyze_question_type(user_input)
                    
                    if any(question_types.values()):  # If we detected specific question types
                        answer = (
                            "I'll help analyze this based on the available financial data. Let me provide some insights:\n\n"
                            "[Detailed analysis would appear here based on the specific question type]\n\n"
                            "For a more comprehensive analysis, I would need:\n"
                            "- More specific details about what you're looking for\n"
                            "- Additional context about your analysis needs\n"
                            "- Any particular metrics or time periods you're interested in\n\n"
                            "Would you like me to proceed with the available information?"
                        )
                    elif not is_report_summary_request(user_input):
                        answer = (
                            "I can help analyze the financial reports. Could you please clarify or rephrase your question? "
                            "For example, you could ask about:\n"
                            "- Key financial metrics\n"
                            "- Trend analysis\n"
                            "- Company performance\n"
                            "- Financial ratios\n"
                            "- Comparisons with previous periods\n\n"
                            "Or would you like me to provide a summary of the available reports?"
                        )
                
                st.session_state.chat_history.append((user_input, answer))
                
            except Exception as e:
                error_msg = "I encountered an error processing your request. Please try again with a different question or ask for a report summary."
                st.session_state.chat_history.append((user_input, error_msg))

    # Display chat history
    for user_msg, bot_msg in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(user_msg)
        with st.chat_message("assistant"):
            st.write(bot_msg)


if __name__ == "__main__":
    run_financial_QnA_chatbot()