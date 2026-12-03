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


def _analyst():
    from huddle_desk.objects import Analyst

    return Analyst(
        affiliation="Energy Institute",
        name="Dr. Rao",
        role="Grid economist",
        description="Focuses on storage costs, deployment rates and grid reliability.",
    )


def test_real_laya_judges_interview_done_with_full_answers():
    from langchain_core.messages import AIMessage, HumanMessage

    messages = [
        HumanMessage(content="So you said you were writing an article on grid batteries.", name="analyst"),
        HumanMessage(content="What has happened to storage costs?", name="analyst"),
        AIMessage(
            content="Lithium-ion pack prices fell 89 percent between 2010 and 2023, to about $139 per kWh. "
            "Utility-scale installs in the US reached 12.3 GW in 2023, up from 4 GW in 2021.",
            name="expert",
        ),
        HumanMessage(content="How does that affect reliability?", name="analyst"),
        AIMessage(
            content="ERCOT cut evening peak shortfalls by roughly 2.1 GW in summer 2023 using 4-hour batteries, "
            "and CAISO reports batteries supplying up to 8 GW at the 7pm ramp.",
            name="expert",
        ),
    ]
    decision = decisions.interview_done(_analyst(), messages)
    assert isinstance(decision, decisions.InterviewDecision)
    assert isinstance(decision.probability, float)
    assert 0.0 <= decision.probability <= 1.0


def test_real_laya_judges_interview_done_with_no_expert_answer():
    from langchain_core.messages import HumanMessage

    messages = [HumanMessage(content="Hello, I have a question.", name="analyst")]
    decision = decisions.interview_done(_analyst(), messages)
    assert isinstance(decision, decisions.InterviewDecision)
    assert isinstance(decision.probability, float)
    assert 0.0 <= decision.probability <= 1.0
