# AI Day Trader

An asynchronous, terminal-native autonomous day-trading system built on the
Alpaca Trade API, with a live Textual dashboard, a SQLite decision/trade
ledger, and hard risk guardrails.

## Status: Phase 2 — adaptive learning live

### How the AI decides when to buy and sell

Data flows through one pipeline per closed bar:

```
WebSocket bar ──► IndicatorEngine ──► feature vector (dict)
                                        │  rsi14, macd_hist, macd cross flags,
                                        │  sma20 distance, volume ratio,
                                        │  atr% (volatility), 3-bar return
                                        ▼
                     BaselineMomentumStrategy (candidate generation)
                                        │  proposes buy/sell + base confidence
                                        ▼
                     OnlineTradeModel (the learned gate)
                                        │  P(win | features, action) from its
                                        │  own trade history; below MIN_WIN_PROB
                                        │  → [VETO], journaled but not traded
                                        ▼
                     risk sizing ──► bracket order ──► ledger entry
                                        (same feature vector journaled)

bracket leg fills (stop or target) ──► realized PnL ──► learn() SGD step
        loss → penalize this state-action pair (P(win) drops)
        win  → reinforce it (P(win) rises)
        weights persist to SQLite → survives restarts
```

The learner is an incremental logistic regression with online feature
standardization (`trader/engine/learner.py`): every closed trade is one
SGD update, so the model continuously tracks regime change instead of
being frozen at train time. Until it has seen `LEARNER_MIN_SAMPLES`
outcomes it observes without veto power; after that, setups it has lost
on get blocked (visible as `[VETO]` lines with the learned P(win) and its
top feature drivers), and setups that win get reinforced. On startup it
restores persisted weights, or replays the ledger's closed-trade history
if none exist.

Implemented:

- **Core async engine** (`trader/engine/core.py`) — orchestrates streams,
  account polling, per-bar evaluation, and metrics on a single event loop.
- **TUI dashboard** (`trader/ui/app.py`) — live activity & rationale feed,
  account/NAV pane, color-coded open positions, performance tracker.
- **Data layers** (`trader/data/`) — async-wrapped Alpaca REST broker plus
  supervised WebSocket streams (market data + trade updates) with
  exponential-backoff reconnection. A `--demo` simulator substitutes both.
- **Safety guardrails** (`trader/engine/risk.py`) — every entry is a bracket
  order (hard SL/TP), position sizing off risk-per-trade, and a daily
  drawdown circuit breaker that liquidates and halts.
- **Ledger schema** (`trader/db/ledger.py`) — every decision is journaled
  with its full feature vector; trades link back to decisions. This is the
  training substrate for phase 2.
- **Strategy interface** (`trader/engine/strategy.py`) — a baseline MACD/RSI
  momentum strategy behind the `Strategy` protocol generates candidates for
  the learned gate to score.
- **Online learner** (`trader/engine/learner.py`) — incremental logistic
  regression over (features, action) pairs, trained on every realized trade
  outcome, persisted in SQLite, with per-decision veto power.

Phase 3 (next): news/sentiment ingestion as additional model features, and
historical-regime matching.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Verify the TUI and event pipeline with no keys:

```powershell
python main.py --demo
```

Paper trading (recommended):

```powershell
copy .env.example .env   # then fill in ALPACA_API_KEY / ALPACA_SECRET_KEY
python main.py
```

Orders are **not** submitted until `TRADING_ENABLED=true` in `.env` — until
then the engine evaluates and logs signals only.

### Keys

| Key | Action |
| --- | ------ |
| `q` | Quit |
| `p` | Pause / resume trading |
| `l` | Liquidate all positions |

## Safety notes

- Default mode is paper (`ALPACA_PAPER=true`). Do not point this at a live
  account until you have watched it trade paper for a meaningful period.
- The circuit breaker (`MAX_DAILY_DRAWDOWN_PCT`) liquidates everything and
  halts entries for the session once tripped.
- `DAY_TRADING_MODE=true` (default) blocks new entries in the last 10
  minutes of the session and flattens all positions 5 minutes before the
  close, so nothing is held overnight. It follows Alpaca's market clock,
  so early-close days are handled automatically.
- Every order is a bracket; there is no code path that opens an unprotected
  position.
