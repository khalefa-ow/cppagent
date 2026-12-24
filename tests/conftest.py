import shutil
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def tiny_cpp_project(tmp_path) -> str:
    """A fresh copy of tests/fixtures/tiny_cpp_project under tmp_path, so tests that patch
    or compile it never mutate the shared fixture or leak build/ directories into the repo."""
    dest = tmp_path / "tiny_cpp_project"
    shutil.copytree(FIXTURES_DIR / "tiny_cpp_project", dest)
    return str(dest)
