"""Entry point for the Momentum Trading System.

Starts the FastAPI dashboard server and the rebalancing scheduler
in parallel. The scheduler runs daily checks; the API serves the
dashboard frontend.

Usage:
    # Paper trading (default)
    python main.py

    # Live trading
    TRADING_MODE=live python main.py

    # API server only (no scheduler)
    python main.py --api-only

    # Scheduler only (no API)
    python main.py --scheduler-only
"""

import argparse
import logging
import os
import signal
import sys
import threading

import uvicorn


def setup_logging() -> None:
    """Configure structured logging for the application."""
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def run_scheduler(paper: bool) -> None:
    """Start the momentum scheduler in a background thread."""
    from src.scheduler.scheduler import MomentumScheduler

    scheduler = MomentumScheduler(paper=paper)
    logging.getLogger(__name__).info(
        "Scheduler started (mode=%s)", "paper" if paper else "live"
    )
    scheduler.start()


def run_api(host: str, port: int) -> None:
    """Start the FastAPI dashboard server."""
    uvicorn.run(
        "src.api.app:app",
        host=host,
        port=port,
        log_level="info",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Momentum Trading System")
    parser.add_argument(
        "--api-only", action="store_true", help="Run API server only"
    )
    parser.add_argument(
        "--scheduler-only", action="store_true", help="Run scheduler only"
    )
    parser.add_argument("--host", default="0.0.0.0", help="API host")
    parser.add_argument("--port", type=int, default=8000, help="API port")
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    paper = os.environ.get("TRADING_MODE", "paper").lower() != "live"
    mode = "PAPER" if paper else "LIVE"
    logger.info("=== Momentum Trading System (%s) ===", mode)

    # Ensure data directories exist
    os.makedirs("data/logs", exist_ok=True)
    os.makedirs("data/state", exist_ok=True)

    if args.scheduler_only:
        run_scheduler(paper)
        return

    if args.api_only:
        run_api(args.host, args.port)
        return

    # Run both: scheduler in background thread, API in main thread
    scheduler_thread = threading.Thread(
        target=run_scheduler, args=(paper,), daemon=True, name="scheduler"
    )
    scheduler_thread.start()
    logger.info("Scheduler thread started")

    try:
        run_api(args.host, args.port)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        sys.exit(0)


if __name__ == "__main__":
    main()
