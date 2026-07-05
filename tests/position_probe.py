"""Read-only snapshot: open positions, their protective bracket legs,
time to close, and the ledger's view. Safe to run alongside the app.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

c = TradingClient(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"), paper=True)

clock = c.get_clock()
mins_to_close = (clock.next_close - clock.timestamp).total_seconds() / 60
print(f"market open: {clock.is_open} | minutes to close: {mins_to_close:.0f}")

acct = c.get_account()
print(f"equity ${float(acct.equity):,.2f} | day P&L "
      f"${float(acct.equity) - float(acct.last_equity):+,.2f}")

print("--- positions ---")
for p in c.get_all_positions():
    print(f"{p.symbol:5} {p.side.value:5} qty={p.qty:>6} entry=${float(p.avg_entry_price):,.2f} "
          f"now=${float(p.current_price):,.2f} uP&L=${float(p.unrealized_pl):+,.2f} "
          f"({float(p.unrealized_plpc) * 100:+.2f}%)")

print("--- open orders (bracket legs) ---")
orders = c.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=50, nested=True))
for o in orders:
    price = o.limit_price or o.stop_price or ""
    print(f"{o.symbol:5} {o.side.value:4} {o.order_type.value:10} qty={o.qty:>6} "
          f"@ {price} [{o.status.value}]")

print("--- ledger ---")
import sqlite3

db = sqlite3.connect("trader.db")
for r in db.execute("SELECT symbol, side, qty, entry_price, status, pnl FROM trades"
                    " ORDER BY id DESC LIMIT 12"):
    print(r)
