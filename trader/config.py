"""Application settings loaded from environment / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw else default


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    api_key: str
    secret_key: str
    paper: bool
    demo: bool
    watchlist: tuple[str, ...]
    data_feed: str
    trading_enabled: bool
    max_daily_drawdown_pct: float
    risk_per_trade_pct: float
    stop_loss_pct: float
    take_profit_pct: float
    max_open_positions: int
    account_poll_seconds: float
    db_path: str
    min_win_prob: float
    learner_min_samples: int
    day_trading_mode: bool

    @property
    def mode_label(self) -> str:
        if self.demo:
            return "DEMO"
        return "PAPER" if self.paper else "LIVE"

    @classmethod
    def load(cls, demo: bool = False) -> "Settings":
        api_key = os.getenv("ALPACA_API_KEY", "")
        secret_key = os.getenv("ALPACA_SECRET_KEY", "")
        if not demo and not (api_key and secret_key):
            raise SystemExit(
                "ALPACA_API_KEY / ALPACA_SECRET_KEY not set. "
                "Copy .env.example to .env and fill them in, or run with --demo."
            )
        watchlist = tuple(
            s.strip().upper()
            for s in os.getenv("WATCHLIST", "AAPL,MSFT,NVDA,SPY").split(",")
            if s.strip()
        )
        return cls(
            api_key=api_key,
            secret_key=secret_key,
            paper=_bool("ALPACA_PAPER", True),
            demo=demo,
            watchlist=watchlist,
            data_feed=os.getenv("DATA_FEED", "iex").lower(),
            # Demo runs against the simulator, so trading is always safe to enable.
            trading_enabled=_bool("TRADING_ENABLED", False) or demo,
            max_daily_drawdown_pct=_float("MAX_DAILY_DRAWDOWN_PCT", 3.0),
            risk_per_trade_pct=_float("RISK_PER_TRADE_PCT", 0.5),
            stop_loss_pct=_float("STOP_LOSS_PCT", 1.0),
            take_profit_pct=_float("TAKE_PROFIT_PCT", 2.0),
            max_open_positions=_int("MAX_OPEN_POSITIONS", 5),
            account_poll_seconds=_float("ACCOUNT_POLL_SECONDS", 5.0),
            db_path=os.getenv("DB_PATH", "trader.db"),
            min_win_prob=_float("MIN_WIN_PROB", 0.45),
            learner_min_samples=_int("LEARNER_MIN_SAMPLES", 10),
            day_trading_mode=_bool("DAY_TRADING_MODE", True),
        )
