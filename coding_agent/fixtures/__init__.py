"""Offline fixture packages for coding-agent tests and benchmarks."""
from pathlib import Path

MINI_BILLING_DIR = Path(__file__).resolve().parent / "mini_billing"

__all__ = ["MINI_BILLING_DIR"]
