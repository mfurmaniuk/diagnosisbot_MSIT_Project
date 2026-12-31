"""Tests for the Claude layer. A fake client is used: nothing is sent, nothing is billed."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

import chatbot
import claude_assistant
from claude_assistant import (ClaudeAssistant, build_messages, build_tools,
                              load_assistant)
from conftest import ExplodingModel
from data_layer import load_severity
from safety import CRISIS_MESSAGE, DISCLAIMER, EMERGENCY_MESSAGE
from symptoms import tokenize


def text(content, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason,
                           content=[SimpleNamespace(type="text", text=content)])


def calls(*tools, stop_reason="tool_use"):
    return SimpleNamespace(stop_reason=stop_reason, content=[
        SimpleNamespace(type="tool_use", id=f"call_{i}", name=name, input=tool_input)
        for i, (name, tool_input) in enumerate(tools)])


class FakeClient:
    """Replays scripted responses and records each request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def tool_results(self):
        """The tool results sent with the latest request."""
        return self.requests[-1]["messages"][-1]["content"]


@pytest.fixture
def ask(make_context):
    """Send one message through get_response() with scripted Claude responses."""
    def _ask(inp, *responses, history=None, **context):
        ctx = make_context(**{"tag": "sick", **context})
        ctx.severity = load_severity()
        client = FakeClient(*responses)
        ctx.assistant = ClaudeAssistant(client=client, model="test-model")
        history = [] if history is None else history
        return chatbot.get_response(inp, ctx, history), client, history

    return _ask


# --- What is sent -------------------------------------------------------------

@pytest.mark.parametrize("inp, expected", [
    ("I have chest pain", EMERGENCY_MESSAGE),
    ("my chest hurts", EMERGENCY_MESSAGE),
    ("I want to kill myself", CRISIS_MESSAGE),
])
def test_emergencies_are_never_sent(ask, inp, expected):
    response, client, history = ask(inp, router=ExplodingModel())
    assert response == expected
    assert client.requests == [] and history == []


def test_clear_small_talk_stays_local(ask):
    _, client, _ = ask("Hi", tag="greeting", similarity=0.95)
    assert client.requests == []


@pytest.mark.parametrize("inp, similarity", [
    ("hello, can you explain that again?", 0.6),
    ("hi, I have a headache", 0.95),
])
def test_unclear_small_talk_goes_to_claude(ask, inp, similarity):
    _, client, _ = ask(inp, text("Sure."), tag="greeting", similarity=similarity)
    assert len(client.requests) == 1


def test_empty_input_is_not_sent(ask):
    _, client, _ = ask("  ")
    assert client.requests == []


def test_history_is_sent_as_plain_text():
    history = [{"user": "I itch", "bot": f"Since when?\n{DISCLAIMER}"}]
    assert build_messages("two days", history) == [
        {"role": "user", "content": "I itch"},
        {"role": "assistant", "content": "Since when?"},
        {"role": "user", "content": "two days"},
    ]


# --- Answers ------------------------------------------------------------------

def test_reply_gets_disclaimer_and_is_remembered(ask):
    response, _, history = ask("I feel odd", text("What do you feel?"))
    assert response == f"What do you feel?\n{DISCLAIMER}"
    assert history == [{"user": "I feel odd", "bot": response}]


def test_symptoms_go_through_the_local_model(ask):
    response, client, _ = ask(
        "my skin is itchy and I have a rash",
        calls(("check_symptoms", {"symptoms": ["itching", "skin rash"]})),
        text("It could be a few things."), disease_probs={15: 0.6, 4: 0.3})
    [result] = client.tool_results()
    content = json.loads(result["content"])
    assert content["clear_match"] is False
    assert [c["fit"] for c in content["closest_conditions"][:2]] == ["60%", "30%"]
    assert content["severity"] == {"itching": 1, "skin rash": 3}
    assert response.startswith("It could be a few things.")


@pytest.mark.parametrize("name", ["Hypothyroidism", "underactive thyroid"])
def test_lookup_returns_stored_data(ask, lookup_data, name):
    _, client, _ = ask("tell me", calls(("lookup_disease", {"name": name})), text("ok"))
    content = json.loads(client.tool_results()[0]["content"])
    descriptions = dict(lookup_data[0])
    assert content["description"] == descriptions["Hypothyroidism"]
    assert len(content["treatment_steps"]) == 4


@pytest.mark.parametrize("tool, tool_input", [
    ("lookup_disease", {"name": "Hypothyroid"}),
    ("lookup_disease", {}),
    ("check_symptoms", {"symptoms": ["purple elbows"]}),
    ("check_symptoms", {"symptoms": []}),
    ("check_symptoms", {"symptoms": "itching"}),
    ("delete_everything", {}),
])
def test_bad_tool_calls_return_an_error_to_claude(ask, tool, tool_input):
    _, client, _ = ask("hm", calls((tool, tool_input)), text("ok"))
    assert client.tool_results()[0]["is_error"] is True


def test_all_results_go_back_in_one_message(ask):
    _, client, _ = ask("compare", calls(("lookup_disease", {"name": "Malaria"}),
                                        ("lookup_disease", {"name": "Dengue"})), text("ok"))
    assert [r["tool_use_id"] for r in client.tool_results()] == ["call_0", "call_1"]


# --- Emergencies Claude notices -----------------------------------------------

@pytest.mark.parametrize("tools, expected", [
    ([("show_emergency_message", {"kind": "medical"})], EMERGENCY_MESSAGE),
    ([("show_emergency_message", {"kind": "crisis"})], CRISIS_MESSAGE),
    ([("show_emergency_message", {})], EMERGENCY_MESSAGE),
    ([("check_symptoms", {"symptoms": ["nausea", "chest pain"]})], EMERGENCY_MESSAGE),
    # A misnamed symptom must not hide the emergency.
    ([("check_symptoms", {"symptoms": ["purple elbows", "chest pain"]})], EMERGENCY_MESSAGE),
    ([("check_symptoms", {"symptoms": ["chest pain"]}),
      ("show_emergency_message", {"kind": "crisis"})], CRISIS_MESSAGE),
])
def test_emergency_ends_the_turn_with_the_fixed_text(ask, tools, expected):
    response, client, history = ask("an elephant sits on me", calls(*tools))
    assert response == expected
    assert len(client.requests) == 1 and history == []


# --- Failures fall back to the local pipeline ---------------------------------

def api_error(cls, status):
    request = httpx2.Request("POST", "https://example.invalid")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


@pytest.mark.parametrize("failure, reason", [
    (api_error(anthropic.AuthenticationError, 401), "ANTHROPIC_API_KEY"),
    (api_error(anthropic.PermissionDeniedError, 403), "not allowed"),
    (api_error(anthropic.NotFoundError, 404), "test-model"),
    (api_error(anthropic.RateLimitError, 429), "rate limit"),
    (api_error(anthropic.InternalServerError, 500), "error 500"),
    (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://example.invalid")),
     "could not be reached"),
    (text("half an ans", stop_reason="max_tokens"), "max_tokens"),
    (text("", stop_reason="refusal"), "refusal"),
    (text(""), "empty"),
    # A call in a cut-off response may be incomplete, so it must not run.
    (calls(("lookup_disease", {"name": "Mal"}), stop_reason="max_tokens"), "max_tokens"),
])
def test_failure_uses_the_local_answer(ask, capsys, failure, reason):
    response, client, history = ask("I have itching and skin rash", failure)
    assert "Based on your symptoms (skin rash, itching)" in response
    assert response.endswith(DISCLAIMER)
    assert reason in capsys.readouterr().out
    assert len(client.requests) == 1 and len(history) == 1


def test_endless_tool_calls_are_stopped(ask, capsys):
    loop = [calls(("lookup_disease", {"name": "Malaria"}))] * 10
    response, client, _ = ask("I have itching", *loop)
    assert len(client.requests) == claude_assistant.MAX_REQUESTS_PER_MESSAGE
    assert "too many steps" in capsys.readouterr().out
    assert "itching" in response


# --- Setup --------------------------------------------------------------------

def test_tools_offer_only_known_names(make_context):
    ctx = make_context(tag="sick")
    symptoms, disease, _ = build_tools(ctx)
    names = symptoms["input_schema"]["properties"]["symptoms"]["items"]["enum"]
    assert len(names) == len(set(names)) == len(ctx.symptom_cols)
    assert "Malaria" in disease["input_schema"]["properties"]["name"]["enum"]
    # Identical requests are needed for prompt caching.
    assert json.dumps(build_tools(ctx)) == json.dumps(build_tools(ctx))


def test_severity_covers_the_symptoms(symptom_training):
    severity = load_severity()
    missing = [c for c in symptom_training[2] if " ".join(tokenize(c)) not in severity]
    # A spelling difference in the source file and a duplicated column.
    assert missing == ["foul_smell_of urine", "fluid_overload.1"]


@pytest.mark.parametrize("setting, key, enabled", [
    (None, "key", False), ("", "key", False), ("off", "key", False),
    ("claude", "", False), ("Claude", "key", True),
])
def test_claude_is_off_by_default(monkeypatch, setting, key, enabled):
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    if setting is None:
        monkeypatch.delenv("TRIAGEBOT_ASSISTANT")
    else:
        monkeypatch.setenv("TRIAGEBOT_ASSISTANT", setting)
    assert (load_assistant() is not None) == enabled


def test_unknown_setting_is_rejected(monkeypatch):
    monkeypatch.setenv("TRIAGEBOT_ASSISTANT", "yes")
    with pytest.raises(ValueError):
        load_assistant()


@pytest.mark.parametrize("assistant", [None, object()])
def test_privacy_notice_is_shown_only_when_claude_is_on(monkeypatch, capsys, assistant):
    monkeypatch.setattr("builtins.input", lambda prompt: "/bye")
    chatbot.chat(SimpleNamespace(assistant=assistant))
    assert (claude_assistant.PRIVACY_NOTICE in capsys.readouterr().out) == (assistant is not None)
