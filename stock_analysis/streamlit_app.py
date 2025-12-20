import streamlit as st
import os
from typing_extensions import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from openai import OpenAI
import yfinance as yf
import requests
from datetime import datetime

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Stock Analysis Agent",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .recommendation-box {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .buy { background-color: #d4edda; border-left: 4px solid #28a745; }
    .hold { background-color: #fff3cd; border-left: 4px solid #ffc107; }
    .sell { background-color: #f8d7da; border-left: 4px solid #dc3545; }
    </style>
""", unsafe_allow_html=True)

# Initialize OpenAI client
@st.cache_resource
def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("⚠️ OPENAI_API_KEY not found in environment variables")
        st.stop()
    return OpenAI(api_key=api_key)

client = get_openai_client()

# Reducer function for replacing string values
def replace_value(old_value, new_value):
    """Reducer that replaces the old value with the new one"""
    return new_value

# State Definition
class StockAnalysisState(TypedDict):
    ticker: str
    stock_data: Annotated[str, replace_value]
    news_data: Annotated[str, replace_value]
    investment_decision: str

# Node 1: Get Stock Data from Yahoo Finance
def get_stock_data(state: StockAnalysisState) -> dict:
    """Fetches historical stock data for the given ticker"""
    ticker = state["ticker"]
    
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        hist = stock.history(period="1y")
        
        # Calculate metrics
        current_price = hist['Close'].iloc[-1]
        price_1y_ago = hist['Close'].iloc[0]
        price_change = current_price - price_1y_ago
        price_change_pct = (price_change / price_1y_ago) * 100
        
        hist['MA50'] = hist['Close'].rolling(window=50).mean()
        hist['MA200'] = hist['Close'].rolling(window=200).mean()
        
        avg_volume = hist['Volume'].tail(30).mean()
        recent_volume = hist['Volume'].iloc[-1]
        
        stock_summary = f"""
Stock Analysis for {ticker}:
============================
Company Name: {info.get('longName', 'N/A')}
Current Price: ${current_price:.2f}
Price 1 Year Ago: ${price_1y_ago:.2f}
Price Change: ${price_change:.2f} ({price_change_pct:.2f}%)
52-Week High: ${hist['High'].max():.2f}
52-Week Low: ${hist['Low'].min():.2f}
50-Day MA: ${hist['MA50'].iloc[-1]:.2f}
200-Day MA: ${hist['MA200'].iloc[-1]:.2f}
Recent Volume: {recent_volume:,.0f}
Average Volume (30 days): {avg_volume:,.0f}
Market Cap: ${info.get('marketCap', 0):,.0f}
P/E Ratio: {info.get('trailingPE', 'N/A')}
Dividend Yield: {info.get('dividendYield', 0) * 100 if info.get('dividendYield') else 0:.2f}%
        """
        
        return {"stock_data": stock_summary}
        
    except Exception as e:
        return {"stock_data": f"Error fetching stock data: {str(e)}"}

# Node 2: Get Current News using Serper API
def get_stock_news(state: StockAnalysisState) -> dict:
    """Fetches current news articles for the given ticker"""
    ticker = state["ticker"]
    
    try:
        serper_api_key = os.getenv("SERPER_API_KEY")
        
        if not serper_api_key:
            return {"news_data": "Error: SERPER_API_KEY not found in environment variables"}
        
        url = "https://google.serper.dev/news"
        query = f"{ticker} stock news"
        
        headers = {
            "X-API-KEY": serper_api_key,
            "Content-Type": "application/json"
        }
        
        payload = {"q": query, "num": 10}
        
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        news_articles = data.get("news", [])
        
        if news_articles:
            news_summary = f"Recent News for {ticker}:\n"
            news_summary += "=" * 50 + "\n\n"
            
            for i, article in enumerate(news_articles[:10], 1):
                title = article.get("title", "N/A")
                snippet = article.get("snippet", "N/A")
                source = article.get("source", "N/A")
                date = article.get("date", "N/A")
                link = article.get("link", "")
                
                news_summary += f"{i}. {title}\n"
                news_summary += f"   Source: {source} | Date: {date}\n"
                news_summary += f"   Summary: {snippet}\n"
                news_summary += f"   Link: {link}\n\n"
            
            return {"news_data": news_summary}
        else:
            return {"news_data": f"No recent news found for {ticker}"}
            
    except Exception as e:
        return {"news_data": f"Error fetching news: {str(e)}"}

# Node 3: Analyze and Conclude Investment Decision
def analyze_investment_decision(state: StockAnalysisState) -> dict:
    """Analyzes stock data and news to provide investment recommendation"""
    ticker = state["ticker"]
    stock_data = state["stock_data"]
    news_data = state["news_data"]
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a financial analyst expert. Analyze stock data and news to provide clear, data-driven investment recommendations. Consider technical indicators, price trends, market sentiment from news, and overall market conditions."
                },
                {
                    "role": "user",
                    "content": f"""
Please analyze the following stock data and news for {ticker} and provide a comprehensive investment recommendation.

STOCK DATA:
{stock_data}

RECENT NEWS:
{news_data}

Based on this information, provide:
1. A summary of key findings
2. Risk assessment
3. Clear investment recommendation (BUY, HOLD, or SELL)
4. Reasoning for your recommendation
5. Key factors to monitor

Format your response in a clear, professional manner.
                    """
                }
            ],
            temperature=0.3
        )
        
        return {"investment_decision": response.choices[0].message.content}
        
    except Exception as e:
        return {"investment_decision": f"Error in investment analysis: {str(e)}"}

# Build the LangGraph Workflow
@st.cache_resource
def build_stock_analysis_workflow():
    """Creates and compiles the stock analysis workflow graph"""
    workflow = StateGraph(StockAnalysisState)
    
    workflow.add_node("get_stock_data", get_stock_data)
    workflow.add_node("get_stock_news", get_stock_news)
    workflow.add_node("analyze_decision", analyze_investment_decision)
    
    workflow.add_edge(START, "get_stock_data")
    workflow.add_edge(START, "get_stock_news")
    workflow.add_edge("get_stock_data", "analyze_decision")
    workflow.add_edge("get_stock_news", "analyze_decision")
    workflow.add_edge("analyze_decision", END)
    
    return workflow.compile()

# Main UI
def main():
    st.markdown('<p class="main-header">📈 Stock Analysis Agent</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Investment Recommendations using LangGraph</p>', unsafe_allow_html=True)
    
    # Sidebar for API key info
    with st.sidebar:
        st.header("⚙️ Configuration")
        st.info("**Required API Keys:**\n- OPENAI_API_KEY\n- SERPER_API_KEY")
        st.markdown("---")
        st.caption("Enter a stock ticker symbol (e.g., AAPL, MSFT, GOOGL) to get AI-powered investment analysis.")
    
    # Input section
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        ticker = st.text_input(
            "Enter Stock Ticker",
            value="AAPL",
            placeholder="e.g., AAPL, MSFT, GOOGL",
            help="Enter a valid stock ticker symbol"
        ).upper()
    
    analyze_button = st.button("🔍 Analyze Stock", type="primary", use_container_width=True)
    
    if analyze_button and ticker:
        # Initialize state
        initial_state = StockAnalysisState(
            ticker=ticker,
            stock_data="",
            news_data="",
            investment_decision=""
        )
        
        # Build workflow
        chain = build_stock_analysis_workflow()
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Fetch data
            status_text.info("🔄 Fetching stock data and news...")
            progress_bar.progress(30)
            
            # Run workflow
            result = chain.invoke(initial_state)
            
            progress_bar.progress(70)
            status_text.info("🤔 Analyzing data and generating recommendation...")
            
            progress_bar.progress(100)
            status_text.success("✅ Analysis complete!")
            
            # Display results
            st.markdown("---")
            
            # Stock Data Section
            st.header("📊 Stock Data")
            st.code(result['stock_data'], language=None)
            
            # News Section
            st.header("📰 Recent News")
            st.code(result['news_data'], language=None)
            
            # Investment Decision Section
            st.header("💡 Investment Recommendation")
            
            # Extract recommendation type for styling
            decision_text = result['investment_decision'].upper()
            if 'BUY' in decision_text and 'SELL' not in decision_text:
                st.markdown(f'<div class="recommendation-box buy">', unsafe_allow_html=True)
            elif 'SELL' in decision_text:
                st.markdown(f'<div class="recommendation-box sell">', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="recommendation-box hold">', unsafe_allow_html=True)
            
            st.markdown(result['investment_decision'])
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Clear progress
            progress_bar.empty()
            status_text.empty()
            
        except Exception as e:
            st.error(f"❌ Error during analysis: {str(e)}")
            progress_bar.empty()
            status_text.empty()
    
    elif analyze_button and not ticker:
        st.warning("⚠️ Please enter a stock ticker symbol")
    
    # Footer
    st.markdown("---")
    st.caption("💡 **Tip:** This tool uses AI to analyze stock data and news. Always do your own research before making investment decisions.")

if __name__ == "__main__":
    main()

