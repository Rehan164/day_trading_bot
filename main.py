"""Entry point.

    python main.py           # live/paper mode (requires .env with Alpaca keys)
    python main.py --demo    # synthetic market, no keys needed
"""
from __future__ import annotations

import argparse

from trader.config import Settings
from trader.engine.core import Engine
from trader.events import EventBus
from trader.ui.app import TraderApp


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous AI day-trading terminal")
    parser.add_argument(
        "--demo", action="store_true",
        help="run against a simulated market (no API keys required)",
    )
    args = parser.parse_args()

    settings = Settings.load(demo=args.demo)
    bus = EventBus()
    engine = Engine(settings, bus)
    TraderApp(engine).run()


if __name__ == "__main__":
    main()
