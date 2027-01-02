from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def sdk():
    return pytest.importorskip("vade_sdk")


@pytest.fixture
def event_sdk(sdk):
    if not hasattr(sdk.ModuleApp, "subscribe_events"):
        pytest.skip("requires SDK event subscriptions; legacy SDK is covered by the fallback test")
    return sdk
