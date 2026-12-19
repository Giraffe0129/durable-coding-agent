from pathlib import Path
import shutil
import sys
import uuid

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def tmp_path():
    """Use a normal-permission directory under the project .tmp folder.

    The Windows sandbox used for this repository may not be able to enter
    directories created with pytest/tempfile 0o700 permissions. These tests
    only need isolated paths, so create them with ordinary permissions.
    """
    root = PROJECT_ROOT / ".tmp" / "coding-agent-tests" / uuid.uuid4().hex
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(autouse=True)
def _shutdown_warm_pytest_workers_after_test():
    """Keep long-lived pytest workers from leaking across test cases."""
    yield
    from coding_agent.tools.run_pytest import shutdown_warm_workers

    shutdown_warm_workers()
