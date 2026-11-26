"""
AI Stock Sentiment Dashboard
----------------------------
Type a ticker -> see its price chart (with 20/50-day moving averages)
next to an AI sentiment score built from its latest news headlines.

Run locally:  streamlit run app.py
"""

import pandas as pd
import streamlit as st
import yfinance as yf
import altair as alt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="AI Stock Sentiment Dashboard", layout="wide")
st.title("📈 AI Stock Sentiment Dashboard")
st.caption("Price action + news sentiment, side by side. Built with Python, yfinance and NLP sentiment analysis.")

# ---------- Sidebar inputs ----------
ticker = st.sidebar.text_input("Ticker symbol", value="SPY").upper().strip()
period = st.sidebar.selectbox("Price history", ["3mo", "6mo", "1y", "2y", "5y", "10y"], index=1)

if not ticker:
    st.stop()

# ---------- Price data ----------
@st.cache_data(ttl=900)
def load_prices(symbol: str, per: str) -> pd.DataFrame:
    df = yf.download(symbol, period=per, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

try:
    prices = load_prices(ticker, period)
except Exception:
    prices = pd.DataFrame()

if prices.empty:
    st.error(f"No price data found for '{ticker}'. Check the ticker symbol and try again.")
    st.stop()

prices["MA20"] = prices["Close"].rolling(20).mean()
prices["MA50"] = prices["Close"].rolling(50).mean()
prices["MA150"] = prices["Close"].rolling(150).mean()
prices["MA200"] = prices["Close"].rolling(200).mean()

last_close = float(prices["Close"].iloc[-1])
prev_close = float(prices["Close"].iloc[-2])
day_change = last_close - prev_close
day_pct = day_change / prev_close * 100

c1, c2, c3 = st.columns(3)
c1.metric(f"{ticker} last close", f"${last_close:,.2f}", f"{day_change:+.2f} ({day_pct:+.2f}%)")
c2.metric("Period high", f"${float(prices['Close'].max()):,.2f}")
c3.metric("Period low", f"${float(prices['Close'].min()):,.2f}")

st.subheader("Price with 20-day, 50-day, 150-day, and 200-day moving averages")
chart_data = prices[["Close", "MA20", "MA50", "MA150", "MA200"]].reset_index().melt("Date", var_name="Series", value_name="Price")
lo = chart_data["Price"].min() * 0.97
hi = chart_data["Price"].max() * 1.03
chart = alt.Chart(chart_data).mark_line().encode(
    x="Date:T",
    y=alt.Y("Price:Q", scale=alt.Scale(domain=[lo, hi])),
    color="Series:N",
).interactive()
st.altair_chart(chart, width="stretch")

# ---------- News + sentiment ----------
st.subheader("Latest news sentiment")

@st.cache_data(ttl=900)
def load_headlines(symbol: str) -> list[str]:
    items = yf.Ticker(symbol).news or []
    titles = []
    for it in items:
        # yfinance has used two shapes over time; handle both.
        title = it.get("title") or (it.get("content") or {}).get("title")
        if title:
            titles.append(title)
    return titles[:12]

headlines = load_headlines(ticker)

if not headlines:
    st.info("No recent headlines returned for this ticker right now. Try a larger name (AAPL, NVDA, MSFT).")
else:
    analyzer = SentimentIntensityAnalyzer()
    rows = []
    for h in headlines:
        score = analyzer.polarity_scores(h)["compound"]  # -1 (very negative) .. +1 (very positive)
        label = "Positive" if score >= 0.05 else ("Negative" if score <= -0.05 else "Neutral")
        rows.append({"Headline": h, "Sentiment": label, "Score": round(score, 3)})

    df_news = pd.DataFrame(rows)
    avg = df_news["Score"].mean()
    mood = "Bullish lean" if avg >= 0.05 else ("Bearish lean" if avg <= -0.05 else "Mixed / neutral")
    st.metric("Average headline sentiment", f"{avg:+.3f}", mood)
    st.dataframe(df_news, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "How it works: prices come from Yahoo Finance via yfinance. Headlines are scored with "
    "VADER, a sentiment model tuned for short text. Scores run from -1 to +1. "
    "Upgrade path: swap VADER for FinBERT (ProsusAI/finbert on Hugging Face), a transformer "
    "model trained specifically on financial text."
)
