import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def tmp_store(tmp_path):
    from headrest.identity import ProfileStore
    return ProfileStore(tmp_path / "profiles")
