# AI Stock Sentiment Dashboard

A small web app that puts a stock's **price action** and its **news sentiment** on one screen.
<img width="2868" height="1518" alt="Dashboard screenshot" src="https://github.com/user-attachments/assets/6efee69f-2a67-47aa-b911-17a5070bdd58" />

Type any ticker (QQQ, NVDA, AAPL, ...) and the app shows:

- Daily price chart with 20-day, 50-day, 150-day, and 200-day moving averages
- The latest news headlines for that ticker, each scored for sentiment
- An average sentiment score (-1 to +1) with a bullish / bearish / neutral read

## How it works

- **Prices:** Yahoo Finance via the `yfinance` Python library
- **News:** the ticker's latest headlines, also via `yfinance`
- **Sentiment:** VADER (a sentiment model tuned for short text), with an upgrade path to
  **FinBERT** (`ProsusAI/finbert`), a transformer model trained on financial text
- **App framework:** Streamlit

## Run it locally

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac:      source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Ideas to extend it

- Backtest: did high-sentiment days tend to come before up moves?
- Monte Carlo tab: simulate thousands of possible price paths for a portfolio
- FinBERT upgrade: replace the VADER scorer with the FinBERT pipeline from Hugging Face

Built by Nikith Jannu — Binghamton University School of Management, Finance (Class of 2030).
