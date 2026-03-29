"""Scheduler package for the momentum trading system.

Provides:
- MomentumScheduler: APScheduler-based daily job that triggers rebalancing
  on the first trading day of each month and retries on subsequent days.
- RebalanceScheduler: Auto-retry scheduler with exponential backoff for
  failed rebalances.
- Trading calendar utilities for NYSE trading day detection.
- Retry scheduler for failed order recovery.
"""

# Ensure submodules are importable for @patch decorators in tests
from src.scheduler import rebalance_scheduler  # noqa: F401
