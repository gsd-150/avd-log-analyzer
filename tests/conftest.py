from pathlib import Path

import pytest

from src.log_loader import load_and_clean_logs


@pytest.fixture
def sample_cleaned():
    path = Path(__file__).resolve().parents[1] / "data" / "sample_logs.csv"
    cleaned, _ = load_and_clean_logs(path)
    return cleaned
