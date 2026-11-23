# House rules

## My settings
These are the lines to change for a different market. Every prompt reads them from here.
- Bar size: daily. A "day" in these rules means one bar, so with hourly bars the 200-day line is the 200-bar line. Daily bars open and close at 00:00 UTC (crypto trades 24/7, so there are no weekends or holidays to skip).
- Data: from 2020-01-01 through 2026-11-12, from Binance spot through the ccxt library (public endpoints, no API key needed). Crypto has no splits or dividends, so no adjustment is needed. The end date is the last fully closed daily bar; drop the still-forming bar. (Yahoo Finance only quotes -USD pairs, not USDT, which is why Binance is the source.)
- Training: 2021-01-01 to 2024-12-31. Locked test: 2025-01-01 to 2026-11-12.
- Study tickers: BTC/USDT ETH/USDT XRP/USDT SOL/USDT DOT/USDT XLM/USDT LINK/USDT ADA/USDT LTC/USDT AVAX/USDT.
- Market ticker: BTC/USDT. Its uptrend and downtrend days stand for the whole market.
- Engine candidates: BTC/USDT ETH/USDT.
- Safe candidates: none yet. USDT itself is the safe asset.
- Cash ticker: USDT. Idle money sits in it. (It has no price series to study, so a candidate "beating cash" means beating 0% return on USDT.)
- Studied but never traded: none yet.
- Sleeve tickers: every study ticker except the cash ticker and the ones never traded.
- Cost: 0.10% of the traded value on every buy and every sell (Binance spot standard taker fee, before any BNB discount).
- Starting money: $100,000.
- Bars per year: 365. Crypto trades every day, so a year is 365 daily bars (equities use 252).
- Return per year: (ending equity / starting equity) to the power of (bars per year / the run's bars), minus 1. Max drawdown: the largest fall from a peak in equity, using closes. Return per drawdown: return per year divided by the size of the max drawdown.
- Profit factor: the total profit of the winning trades divided by the total loss of the losing trades.
- Annualized return of a set of days: the average return of those days, close to close, times bars per year.
- 200-day line: the 200-day simple moving average of the close. A ticker is above its line when that day's close is above that day's line. Signals use this.
- Uptrend day: a day whose previous close was above the previous day's line. Every other day is a downtrend day. Return measures use this, so a day's own move never decides its label.
- RSI(2): the 2-period RSI with Wilder's smoothing.
- Wild day: its 20-day volatility (the standard deviation of the last 20 returns times the square root of bars per year) is above its own median over the previous 365 days. Every other day is calm.

## The system
- The rules the bot trades live in config/system.yaml. The core is whatever that file names: an engine, a safe asset and a line length. Cash means the cash ticker.
- The backtest and the bot import the same signal code from src/signals.py. Signal logic never lives in two places.
- The rules do the trading. AI judgment can only give the core a call of hold, the engine, the safe asset or cash, for 5, 10 or 20 days, and never touches the sleeves. Every call is saved the moment it comes back and never edited, and a live call only counts from the first open after it was saved.
- Paper trading only unless I say live in writing.
- Never open, print or log the .env file or any key.

## How we work
- One job per prompt. If a prompt needs something from an earlier prompt that's missing, stop and tell me which prompt to run.
- A prompt that names a dashboard section writes it to dashboard/sections, reruns dashboard/build.py and opens dashboard/index.html. Every prompt ends with a short plain-English summary and its FINGERPRINT line, with percentages to one decimal and ratios to two.
- config/system.yaml only changes when a prompt says to write it, when the kill check switches a sleeve off, or when I say yes.
- No rule changes because of recent results. A change goes back through the full test process first.
- Scheduled reviews can fix code. They never change rules.
- Every idea that gets tested is counted, including the ones that fail.

<!-- PROVISIONAL (data start moved to 2020-01-01 so the 200-day line is ready by the training start): the ticker list beyond XRP/DOT/XLM/ETH/SOL/LINK, the dates, the engine candidates, the cost, the starting money, bars per year (365) and the wild-day lookback (365) are placeholders chosen when the project was set up. Confirm or change them here; nothing else should hardcode them. -->
