"""Generic agent runtime base.

This package owns the business-agnostic durable execution substrate used by
application layers: SQLite task state, checkpoint snapshots, crash
reconciliation, recovery tools and fault hooks. Application-specific logic
belongs outside this package.
"""
