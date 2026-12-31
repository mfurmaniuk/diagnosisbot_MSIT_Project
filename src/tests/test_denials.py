"""Denied warning signs: "no chest pain" must not trigger, anything unclear must."""

import pytest

import chatbot
from claude_assistant import ClaudeAssistant
from conftest import ExplodingModel
from safety import CRISIS_MESSAGE, DENIAL_REMINDER, DISCLAIMER, EMERGENCY_MESSAGE
from test_claude_assistant import FakeClient, calls, text

DENIED = [
    "no slurred speech",
    "No chest pain.",
    "no, no chest pain",
    "I have no chest pain",
    "I don't have chest pain",
    "I don\u2019t have any chest pain at all",
    "i dont have shortness of breath",
    "I'm not having trouble breathing",
    "I haven't had any seizures",
    "no fever or chest pain",
    "no chest pain, no shortness of breath, no slurred speech",
    "no chest pain or shortness of breath",
    "no chest pain and no trouble breathing",
    "I have a headache but no chest pain",
    "my head hurts, no slurred speech or weakness on one side",
]

STILL_AN_EMERGENCY = [
    # The "no" answers something else.
    "no, chest pain",
    "No. Chest pain",
    "no just chest pain",
    "not only chest pain",
    "no fever, chest pain",
    "no fever and chest pain",
    "no fever but chest pain",
    "no relief from chest pain",
    "no medicine helps my chest pain",
    "no idea why I have chest pain",
    "I don't know if I have chest pain",
    # Partial, past or changing.
    "no chest pain until today",
    "no chest pain when I rest",
    "no chest pain anymore",
    "no chest pain yesterday, but it started an hour ago",
    "I no longer have chest pain",
    "no chest pain now, it comes and goes",
    "I can't go a day without chest pain",
    # Taken back or doubted.
    "no chest pain?",
    "no chest pain, but my chest feels odd",
    "no chest pain, more like a squeezing",
    "no chest pain, but my left arm and jaw ache",
    "no slurred speech but my words come out wrong",
    "no chest pain. actually yes",
    "it's not that I have no chest pain",
    # One sign denied, another present.
    "no chest pain but I can't breathe",
    "no chest pain and shortness of breath",
    "no slurred speech but I passed out",
    # Conclusions rather than signs.
    "I'm not having a heart attack",
    "no stroke",
    # Misspelled: only exact wording is trusted.
    "no chest pian",
]

STILL_A_CRISIS = [
    "I don't want to kill myself",
    "no suicidal thoughts",
    "I'm not suicidal",
    "no chest pain but I want to die",
]


@pytest.mark.parametrize("inp", DENIED)
def test_plain_denial_is_not_an_emergency(make_context, inp):
    response = chatbot.get_response(inp, make_context(tag="greeting", similarity=0.1), [])
    assert EMERGENCY_MESSAGE not in response
    assert DISCLAIMER in response
    assert response.endswith(DENIAL_REMINDER)


@pytest.mark.parametrize("inp, expected", [(t, EMERGENCY_MESSAGE) for t in STILL_AN_EMERGENCY]
                         + [(t, CRISIS_MESSAGE) for t in STILL_A_CRISIS])
def test_anything_unclear_still_triggers(make_context, inp, expected):
    ctx = make_context(router=ExplodingModel(), symptom_model=ExplodingModel())
    history = []
    assert chatbot.get_response(inp, ctx, history) == expected
    assert history == []


def test_other_symptoms_are_still_checked(make_context):
    response = chatbot.get_response("I have a headache but no chest pain",
                                    make_context(tag="sick"), [])
    assert "headache" in response and "chest pain" not in response


def test_denial_alone_is_not_logged_as_misunderstood(make_context, isolated_exceptions_log):
    chatbot.get_response("no chest pain", make_context(tag="greeting", similarity=0.1), [])
    assert not isolated_exceptions_log.exists()


def test_no_reminder_without_a_denial(make_context):
    response = chatbot.get_response("I have a headache", make_context(tag="sick"), [])
    assert DENIAL_REMINDER not in response


def test_claude_gets_the_original_words(make_context):
    ctx = make_context(tag="sick")
    client = FakeClient(text("Good to know."))
    ctx.assistant = ClaudeAssistant(client=client, model="test-model")
    history = []
    response = chatbot.get_response("no slurred speech", ctx, history)
    assert client.requests[0]["messages"][-1]["content"] == "no slurred speech"
    assert response == f"Good to know.\n{DISCLAIMER}\n{DENIAL_REMINDER}"
    # The reminder is not part of the conversation Claude sees later.
    assert DENIAL_REMINDER not in history[0]["bot"]


def test_claude_can_still_raise_an_emergency(make_context):
    ctx = make_context(tag="sick")
    client = FakeClient(calls(("show_emergency_message", {"kind": "medical"})))
    ctx.assistant = ClaudeAssistant(client=client, model="test-model")
    assert chatbot.get_response("no chest pain, I feel doomed", ctx, []) == EMERGENCY_MESSAGE
