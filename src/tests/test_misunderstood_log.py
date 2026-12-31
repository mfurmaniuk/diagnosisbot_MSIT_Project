"""Tests for the log of misunderstood messages: useful, but without personal details."""

import json
from datetime import date

import pytest

import chatbot
import misunderstood_log
from misunderstood_log import known_words, redact


@pytest.fixture
def allowed(make_context):
    return known_words(make_context(tag="greeting"))


@pytest.mark.parametrize("text, expected", [
    ("My name is Jane Doe and I feel wobbly", "my name is _ _ and i feel wobbly"),
    ("I'm 47 and my knee hurts since March 3rd", "im # and my knee hurts since _ #"),
    ("call me on 555-0100 or jane.doe@example.com", "call me on # # or _ _ _ _"),
    ("I live at 12 Oak Street, Springfield", "i _ at # _ _ _"),
    ("José Müller has a rash", "_"),
])
def test_personal_details_are_removed(allowed, text, expected):
    result = redact(text, allowed)
    if text.startswith("José"):
        assert "jos" not in result and "ller" not in result and result.endswith("has a rash")
    else:
        assert result == expected


def test_common_names_are_not_known_words(allowed):
    names = """james mary john patricia robert jennifer michael linda david elizabeth william
               barbara richard susan joseph jessica thomas sarah charles karen maria mohammed
               smith johnson williams brown jones garcia miller davis london chicago boston
               texas california""".split()
    assert [name for name in names if name in allowed] == []


def test_long_messages_are_cut(allowed):
    assert redact("pain " * 100, allowed).split() == ["pain"] * misunderstood_log.MAX_WORDS + ["..."]


def test_entry(make_context, isolated_log):
    ctx = make_context(tag="symptom_check", similarity=0.7512)
    chatbot.get_response("Jane says something weird is going on", ctx, [])
    assert json.loads(isolated_log.read_text()) == {
        "date": date.today().isoformat(), "reason": "no symptoms",
        "closest_intent": "symptom_check", "similarity": 0.75,
        "text": "_ _ something weird is going on"}


def test_log_can_be_turned_off(make_context, isolated_log):
    for tag, similarity in (("greeting", 0.1), ("symptom_check", 0.9)):
        ctx = make_context(tag=tag, similarity=similarity)
        ctx.log_misunderstood = False
        chatbot.get_response("blorp", ctx, [])
    assert not isolated_log.exists()


def test_understood_messages_are_not_logged(make_context, isolated_log):
    chatbot.get_response("I have itching", make_context(tag="symptom_check"), [])
    assert not isolated_log.exists()


def test_log_stops_growing(make_context, isolated_log, monkeypatch):
    monkeypatch.setattr(misunderstood_log, "MAX_LOG_BYTES", 200)
    ctx = make_context(tag="greeting", similarity=0.1)
    for _ in range(20):
        chatbot.get_response("blorp", ctx, [])
    assert 200 <= isolated_log.stat().st_size < 400


def test_unwritable_log_does_not_stop_the_reply(make_context, monkeypatch, tmp_path):
    monkeypatch.setattr(misunderstood_log, "LOG_PATH", str(tmp_path))  # a folder
    ctx = make_context(tag="greeting", similarity=0.1)
    assert chatbot.get_response("blorp", ctx, []) == chatbot.NOT_UNDERSTOOD_MESSAGE
