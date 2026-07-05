"""The core asynchronous orchestrator.

Owns every background task: market/trade streams (or the simulator),
account+positions polling, per-bar evaluation, risk checks, and metric
refreshes. All output flows through the EventBus; the TUI is a pure
consumer.
"""
from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime, timezone

from ..config import Settings
from ..data.broker import AlpacaBroker, Broker
from ..db.ledger import Ledger
from ..events import (
    AccountEvent,
    BarEvent,
    ConnectionEvent,
    EventBus,
    HaltEvent,
    PositionsEvent,
    TradeUpdateEvent,
)
from .indicators import IndicatorEngine
from .learner import OnlineTradeModel
from .risk import CircuitBreaker, build_bracket
from .strategy import BaselineMomentumStrategy, Strategy


def _iso(dt: datetime | None = None) -> str:
    return (dt or datetime.now(timezone.utc)).isoformat()


# Day-trading mode: no new entries in the last 10 minutes of the session,
# and everything is flattened 5 minutes before the close.
EOD_ENTRY_CUTOFF_SECONDS = 600
EOD_FLATTEN_SECONDS = 300


class Engine:
    def __init__(self, settings: Settings, bus: EventBus) -> None:
        self.settings = settings
        self.bus = bus
        self.ledger = Ledger(settings.db_path)
        self.indicators = IndicatorEngine()
        self.strategy: Strategy = BaselineMomentumStrategy()
        self.learner = OnlineTradeModel()
        self.breaker = CircuitBreaker(settings.max_daily_drawdown_pct)
        self.paused = False
        self._halted = False
        self._equity = 0.0
        self._open_position_count = 0
        self._seconds_to_close: float | None = None
        self._eod_announced = False
        self._prev_market_open: bool | None = None
        self._zero_equity_warned = False
        self._first_bar_logged = False
        self._last_bar_monotonic: float | None = None
        self._stall_warned = False
        self._tasks: list[asyncio.Task] = []
        self._bar_queue = self.bus.subscribe()

        self.broker: Broker
        self._streams: list = []
        if settings.demo:
            from ..data.simulator import SimulatedBroker, SimulatedMarket

            market = SimulatedMarket(settings, bus)
            self.broker = SimulatedBroker(market, bus)
            self._streams = [market]
        else:
            from ..data.stream import MarketDataStreamer, TradeUpdateStreamer

            self.broker = AlpacaBroker(
                settings.api_key, settings.secret_key, settings.paper
            )
            self._streams = [
                MarketDataStreamer(settings, bus),
                TradeUpdateStreamer(settings, bus),
            ]

    # ------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        await self.ledger.open()
        await self._restore_model()
        s = self.settings
        self.bus.log(
            f"Engine starting in {s.mode_label} mode | watchlist: {', '.join(s.watchlist)}"
        )
        if not s.trading_enabled:
            self.bus.log(
                "TRADING_ENABLED=false — signals are evaluated and logged but no "
                "orders will be submitted.",
                level="warn",
            )
        self.bus.log(
            f"Guardrails: {s.max_daily_drawdown_pct:.1f}% daily drawdown circuit "
            f"breaker | {s.risk_per_trade_pct:.2f}% risk/trade | brackets "
            f"SL {s.stop_loss_pct:.1f}% / TP {s.take_profit_pct:.1f}%"
        )
        for stream in self._streams:
            self._tasks.append(asyncio.create_task(stream.run()))
        self._tasks.append(asyncio.create_task(self._poll_account()))
        self._tasks.append(asyncio.create_task(self._evaluate_bars()))
        self._tasks.append(asyncio.create_task(self._refresh_metrics()))

    async def stop(self) -> None:
        for stream in self._streams:
            with contextlib.suppress(Exception):
                await stream.stop()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.broker.close()
        await self.ledger.close()

    async def _restore_model(self) -> None:
        """Resume learning where the last session ended: prefer persisted
        weights, otherwise replay the ledger's closed-trade history.
        """
        state = await self.ledger.load_model()
        if state is not None:
            try:
                self.learner = OnlineTradeModel.from_json(state)
                self.bus.log(
                    f"[LEARN] Restored model state ({self.learner.n_updates} trades learned).",
                )
                return
            except Exception as exc:  # noqa: BLE001 — corrupt state falls back to replay
                self.bus.log(f"[LEARN] Could not restore model ({exc}); replaying history.",
                             level="warn")
        history = await self.ledger.closed_trades_for_training()
        for ctx in history:
            self.learner.learn(ctx.features, ctx.action, ctx.pnl > 0)
        if history:
            self.bus.log(
                f"[LEARN] Warm-started model from {len(history)} historical trades."
            )
        else:
            self.bus.log(
                "[LEARN] No trade history yet — model starts neutral and gates "
                f"entries once it has seen {self.settings.learner_min_samples} outcomes."
            )

    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        self.bus.log(
            "Trading paused by user." if self.paused else "Trading resumed by user.",
            level="warn",
        )
        return self.paused

    async def liquidate(self, reason: str) -> None:
        self.bus.log(f"LIQUIDATING all positions — {reason}", level="error")
        try:
            await self.broker.liquidate_all()
        except Exception as exc:  # noqa: BLE001
            self.bus.log(f"Liquidation error: {exc}", level="error")

    # ------------------------------------------------------------ tasks

    async def _poll_account(self) -> None:
        """Account/positions snapshot + circuit breaker on every cycle."""
        failures = 0
        while True:
            try:
                snap = await self.broker.account()
                positions = await self.broker.positions()
                failures = 0
                self._equity = snap.equity
                self._open_position_count = len(positions)
                self.bus.publish(
                    AccountEvent(
                        equity=snap.equity,
                        buying_power=snap.buying_power,
                        cash=snap.cash,
                        day_start_equity=snap.day_start_equity,
                        market_open=snap.market_open,
                    )
                )
                self.bus.publish(PositionsEvent(positions=positions))
                self.bus.publish(ConnectionEvent(channel="rest", status="connected"))

                self._seconds_to_close = snap.seconds_to_close
                if snap.equity <= 0 and not self._zero_equity_warned:
                    self._zero_equity_warned = True
                    self.bus.log(
                        "ACCOUNT HAS NO FUNDS: equity is $0.00 — every trade "
                        "will size to zero and be skipped. Reset your paper "
                        "account balance at app.alpaca.markets, then restart.",
                        level="error",
                    )
                elif snap.equity > 0:
                    self._zero_equity_warned = False
                self._log_market_status(snap.market_open)
                self._check_bar_stall(snap.market_open)
                if self.settings.day_trading_mode:
                    await self._enforce_day_trading(snap.seconds_to_close, positions)

                result = self.breaker.check(snap.equity, snap.day_start_equity)
                if result.tripped and not self._halted:
                    self._halted = True
                    reason = (
                        f"daily drawdown {result.drawdown_pct:.2f}% breached the "
                        f"{self.settings.max_daily_drawdown_pct:.1f}% circuit breaker"
                    )
                    self.bus.publish(HaltEvent(reason=reason))
                    self.bus.log(f"CIRCUIT BREAKER TRIPPED: {reason}", level="error")
                    await self.liquidate(reason)
                    self.bus.log(
                        "Trading halted for the rest of the session.", level="error"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                failures += 1
                self.bus.publish(
                    ConnectionEvent(channel="rest", status="down", detail=str(exc))
                )
                if failures in (1, 5) or failures % 20 == 0:
                    self.bus.log(f"Account poll failed ({exc}) — retrying", level="warn")
            await asyncio.sleep(self.settings.account_poll_seconds)

    def _log_market_status(self, market_open: bool) -> None:
        if market_open == self._prev_market_open:
            return
        self._prev_market_open = market_open
        if market_open:
            self.bus.log(
                "Market is OPEN — bars are collected silently during indicator "
                "warmup (15 bars/symbol, ~15 min); [SCAN] lines begin after that."
            )
        else:
            self.bus.log(
                "Market is CLOSED — connections stay up but no bars will arrive "
                "until the next session. The dashboard will be quiet; this is normal."
            )

    def _check_bar_stall(self, market_open: bool) -> None:
        """Warn if the market is open but no bar has arrived in 3 minutes —
        the one failure mode where a quiet feed is NOT normal.
        """
        if not market_open or self.settings.demo:
            self._stall_warned = False
            return
        now = asyncio.get_event_loop().time()
        if self._last_bar_monotonic is None:
            self._last_bar_monotonic = now  # start the clock at first open poll
            return
        if now - self._last_bar_monotonic > 180:
            if not self._stall_warned:
                self._stall_warned = True
                self.bus.log(
                    "[DATA] No bars received in 3+ minutes while the market is "
                    "open — the data stream may be stalled. The supervisor will "
                    "reconnect automatically if the socket drops.",
                    level="warn",
                )
        else:
            self._stall_warned = False

    async def _enforce_day_trading(self, seconds_to_close: float | None,
                                   positions: list) -> None:
        """No positions may be carried overnight: announce the end-of-day
        window once, then flatten everything shortly before the close.
        """
        if seconds_to_close is None or seconds_to_close > EOD_ENTRY_CUTOFF_SECONDS:
            self._eod_announced = False  # a new session (or long day) resets it
            return
        if not self._eod_announced:
            self._eod_announced = True
            self.bus.log(
                f"[EOD] {seconds_to_close / 60:.0f} min to close — new entries "
                "are blocked; positions flatten "
                f"{EOD_FLATTEN_SECONDS // 60} min before the bell.",
                level="warn",
            )
        if seconds_to_close <= EOD_FLATTEN_SECONDS and positions:
            await self.liquidate(
                "day-trading mode: end-of-day flatten, nothing is held overnight"
            )

    async def _evaluate_bars(self) -> None:
        """Consume closed bars, update indicators, run the strategy, and
        (when allowed) submit bracket orders. Every decision is journaled
        to the ledger with its feature vector.
        """
        while True:
            event = await self._bar_queue.get()
            if isinstance(event, TradeUpdateEvent):
                await self._on_trade_update(event)
                continue
            if not isinstance(event, BarEvent):
                continue
            self._last_bar_monotonic = asyncio.get_event_loop().time()
            if not self._first_bar_logged:
                self._first_bar_logged = True
                self.bus.log(
                    f"[DATA] Live bars flowing (first: {event.symbol} @ "
                    f"${event.close:,.2f}). Warming up indicators — [SCAN] "
                    "starts after 15 bars per symbol."
                )
            state = self.indicators.update(
                event.symbol, event.close, event.volume, event.high, event.low
            )
            if not state.ready:
                bars_seen = len(state.closes)
                if bars_seen in (5, 10):
                    self.bus.log(
                        f"[DATA] {event.symbol} warmup {bars_seen}/15 bars",
                        level="scan",
                    )
                continue
            features = state.snapshot(event.close)
            self.bus.log(
                f"[SCAN] {event.symbol} @ ${event.close:,.2f} | "
                f"RSI {features['rsi14']:.0f} | MACDh {features['macd_hist']:+.3f} | "
                f"vol {features['volume_ratio']:.1f}x",
                level="scan",
            )
            decision = self.strategy.evaluate(event.symbol, features)
            if decision is None:
                continue

            # The learned gate: score this state-action pair against
            # everything the model has learned from its own trade history.
            p_win = self.learner.predict(features, decision.action)
            model_ready = self.learner.n_updates >= self.settings.learner_min_samples
            if model_ready:
                confidence = 0.5 * decision.confidence + 0.5 * p_win
                rationale = (
                    f"{decision.rationale} | learned P(win) {p_win:.0%} "
                    f"(drivers: {self.learner.top_drivers(features, decision.action)})"
                )
            else:
                confidence = decision.confidence
                rationale = (
                    f"{decision.rationale} | learned P(win) {p_win:.0%} "
                    f"(warming up {self.learner.n_updates}/"
                    f"{self.settings.learner_min_samples})"
                )

            veto = model_ready and p_win < self.settings.min_win_prob
            blocked = (
                f"AI veto: learned P(win) {p_win:.0%} < "
                f"{self.settings.min_win_prob:.0%} threshold"
                if veto
                else self._blocked_reason()
            )
            taken = blocked is None
            decision_id = await self.ledger.record_decision(
                ts=_iso(), symbol=event.symbol, action=decision.action,
                confidence=confidence,
                rationale=rationale + (f" | blocked: {blocked}" if blocked else ""),
                features=features, taken=taken,
            )
            tag = decision.action.upper()
            if veto:
                self.bus.log(
                    f"[VETO] {tag} {event.symbol} @ ${event.close:,.2f} | "
                    f"{decision.rationale} — but this setup has lost before: "
                    f"learned P(win) {p_win:.0%} is below the "
                    f"{self.settings.min_win_prob:.0%} threshold. Passing.",
                    level="warn",
                )
                continue
            self.bus.log(
                f"[SIGNAL] {tag} {event.symbol} @ ${event.close:,.2f} | "
                f"Rationale: {rationale} | Confidence: {confidence:.0%}"
                + (f" | NOT EXECUTED ({blocked})" if blocked else ""),
                level="signal" if blocked else "trade",
            )
            if blocked:
                continue

            params = build_bracket(
                self.settings, event.symbol, decision.action, event.close, self._equity
            )
            if params is None:
                risk_dollars = self._equity * self.settings.risk_per_trade_pct / 100
                self.bus.log(
                    f"[SKIP] {event.symbol}: position size rounds to zero "
                    f"(equity ${self._equity:,.2f} -> ${risk_dollars:,.2f} "
                    f"risk/trade vs ${event.close:,.2f} price).",
                    level="warn",
                )
                continue
            try:
                order_id = await self.broker.submit_bracket(params)
            except Exception as exc:  # noqa: BLE001
                self.bus.log(f"[ORDER ERROR] {event.symbol}: {exc}", level="error")
                continue
            await self.ledger.record_entry(
                decision_id=decision_id, order_id=order_id, symbol=event.symbol,
                side=decision.action, qty=params.qty, entry_price=event.close,
                entry_ts=_iso(),
            )
            self.bus.log(
                f"[{tag}] {event.symbol} x{params.qty} @ ~${event.close:,.2f} | "
                f"bracket SL ${params.stop_loss:,.2f} / TP ${params.take_profit:,.2f} "
                f"| order {order_id}",
                level="trade",
            )

    def _blocked_reason(self) -> str | None:
        if self._halted:
            return "circuit breaker halt"
        if self.paused:
            return "paused by user"
        if not self.settings.trading_enabled:
            return "TRADING_ENABLED=false"
        if (
            self.settings.day_trading_mode
            and self._seconds_to_close is not None
            and self._seconds_to_close <= EOD_ENTRY_CUTOFF_SECONDS
        ):
            return "end-of-day window: no new entries this close to the bell"
        if self._open_position_count >= self.settings.max_open_positions:
            return f"max open positions ({self.settings.max_open_positions}) reached"
        return None

    async def _on_trade_update(self, ev: TradeUpdateEvent) -> None:
        self.bus.log(
            f"[ORDER {ev.event.upper()}] {ev.side} {ev.symbol} x{ev.qty:g}"
            + (f" @ ${ev.price:,.2f}" if ev.price else ""),
            level="trade",
        )
        # Reconcile fills with the ledger: same-side fills refine the entry
        # price, opposite-side fills (bracket legs) realize the PnL — and
        # every realized outcome becomes a training example.
        if ev.event == "fill" and ev.price is not None:
            closed = await self.ledger.apply_fill(ev.symbol, ev.side, ev.price, _iso())
            for ctx in closed:
                won = ctx.pnl > 0
                before = self.learner.predict(ctx.features, ctx.action)
                self.learner.learn(ctx.features, ctx.action, won)
                after = self.learner.predict(ctx.features, ctx.action)
                verb = "reinforcing" if won else "penalizing"
                self.bus.log(
                    f"[LEARN] {ctx.symbol} {ctx.action} closed {ctx.pnl:+,.2f} "
                    f"({'win' if won else 'loss'}) — {verb} this setup: "
                    f"P(win|setup) {before:.0%} -> {after:.0%} "
                    f"({self.learner.n_updates} trades learned)",
                    level="signal",
                )
            if closed:
                await self.ledger.save_model(self.learner.to_json(), _iso())

    async def _refresh_metrics(self) -> None:
        while True:
            try:
                metrics = await self.ledger.metrics()
                metrics.learner_updates = self.learner.n_updates
                self.bus.publish(metrics)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — metrics are best-effort
                pass
            await asyncio.sleep(10)
