import os

import pytest

from huddle_desk import decisions
from huddle_desk.config import get_settings

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LAYA_TESTS") != "1", reason="set RUN_LAYA_TESTS=1 to run real Laya"
)


@pytest.fixture(autouse=True)
def _fresh_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("approve", "approve"),
        ("yes", "approve"),
        ("ok", "approve"),
        ("looks good", "approve"),
        ("go ahead", "approve"),
        ("swap the economist for a regulator", "revise"),
    ],
)
def test_real_laya_reads_approval(reply, expected):
    assert decisions.read_approval(reply).outcome == expected
