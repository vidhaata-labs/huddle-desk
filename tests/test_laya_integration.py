"""Checks on real Laya output. Skipped unless RUN_LAYA_TESTS=1, because they download the model."""
import os

import pytest
from langchain_core.messages import AIMessage

from huddle_desk import decisions

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LAYA_TESTS") != "1", reason="set RUN_LAYA_TESTS=1 to run real Laya"
)


@pytest.mark.parametrize(
    "reply,expected",
    [
        # The pre-build gate from the design doc
        ("approve", "approve"),
        ("yes", "approve"),
        ("ok", "approve"),
        ("looks good", "approve"),
        ("go ahead", "approve"),
        ("swap the economist for a regulator", "revise"),
        # The phrasing CLARIFY_QUESTION suggests must always get a reviewer out of the loop
        ("Please revise: remove the banker", "revise"),
        ("Please revise: add more practitioners", "revise"),
        ("Please revise: focus more on security", "revise"),
        ("Please revise: I need local voices", "revise"),
    ],
)
def test_reply_is_read_as(reply, expected):
    assert decisions.read_approval(reply).outcome == expected


@pytest.mark.parametrize(
    "reply",
    ["I want more practitioners", "good, but add a historian", "approved apart from the last one",
     "yes, though I'd drop the banker"],
)
def test_change_request_never_approves(reply):
    assert decisions.read_approval(reply).outcome != "approve"


@pytest.mark.parametrize("reply", ["...", "stop", "hmm", "maybe", "not sure", "no"])
def test_unclear_reply_is_asked_again(reply):
    assert decisions.read_approval(reply).outcome == "unsure"


@pytest.mark.parametrize(
    "message,done",
    [
        ("Thank you so much for your time!", True),
        ("That covers everything for my article. Thank you so much for your time!", True),
        ("What drives the cost of a battery pack?", False),
        ("Thank you, that is very helpful. One more question: how much does it cost?", False),
    ],
)
def test_interview_ends_only_on_a_sign_off(message, done):
    assert decisions.interview_done([AIMessage(message), AIMessage("answer", name="expert")]).done is done


def test_relevant_sources_score_above_the_default_threshold_and_others_below():
    documents = [
        "Lithium-ion battery pack costs fell to 139 dollars per kilowatt-hour, driven by cathode materials.",
        "Nickel and cobalt prices account for much of the price of an EV cell.",
        "The bakery on Elm Street sells sourdough loaves every Saturday morning.",
        "SQL databases use indexes to speed up queries.",
    ]
    scores = decisions.rate_sources(
        "what drives the cost of electric vehicle batteries", [{"url": "u", "content": d} for d in documents]
    )
    threshold = 0.25  # the LAYA_SOURCE_MIN_RELEVANCE default
    assert [score >= threshold for score in scores] == [True, True, False, False]
