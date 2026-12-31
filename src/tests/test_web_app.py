"""Tests for the web app: conversations, limits, and what it must not expose."""

import threading
import time
from types import SimpleNamespace

import pytest

import chatbot
import web_app
from claude_assistant import PRIVACY_NOTICE
from safety import CRISIS_MESSAGE, DISCLAIMER, EMERGENCY_MESSAGE


class FakeAssistant:
    """Answers with the number of earlier exchanges it was given."""

    def reply(self, inp, ctx, history):
        return f"{len(history)} earlier", True


@pytest.fixture
def make_client(make_context):
    def _make(assistant=None, **kwargs):
        ctx = make_context(**({"tag": "sick"} | kwargs))
        ctx.assistant = assistant
        return web_app.create_app(ctx).test_client()

    return _make


def say(client, message, conversation=None):
    return client.post("/api/chat", json={"message": message, "conversation": conversation})


def store_of(client):
    return client.application.extensions["conversations"]


def test_page_shows_emergency_numbers_and_disclaimer(make_client):
    page = make_client().get("/").get_data(as_text=True)
    assert "911" in page and "988" in page and DISCLAIMER in page


@pytest.mark.parametrize("assistant, shown", [(None, False), (FakeAssistant(), True)])
def test_privacy_notice_only_with_claude(make_client, assistant, shown):
    page = make_client(assistant).get("/").get_data(as_text=True)
    # Jinja escapes the apostrophe in the notice.
    assert (PRIVACY_NOTICE.split("'")[0] in page) == shown


def test_symptoms_are_answered_with_the_disclaimer(make_client):
    data = say(make_client(tag="symptom_check"), "I have itching").get_json()
    assert "itching" in data["reply"] and DISCLAIMER in data["reply"]
    assert data["urgent"] is False and data["restarted"] is False


@pytest.mark.parametrize("message, reply", [
    ("I have chest pain", EMERGENCY_MESSAGE),
    ("I want to die", CRISIS_MESSAGE),
])
def test_emergency_is_urgent_and_not_remembered(make_client, message, reply):
    client = make_client(FakeAssistant())
    data = say(client, message).get_json()
    assert data["reply"] == reply and data["urgent"] is True
    _, conversation = store_of(client).get_or_create(data["conversation"])
    assert conversation.history == []


def test_conversations_are_remembered_and_separate(make_client):
    client = make_client(FakeAssistant())
    first = say(client, "I feel ill").get_json()
    assert first["reply"].startswith("0 earlier")
    again = say(client, "since Monday", first["conversation"]).get_json()
    assert again["reply"].startswith("1 earlier")
    assert again["conversation"] == first["conversation"]
    other = say(client, "I feel ill").get_json()
    assert other["reply"].startswith("0 earlier")
    assert other["conversation"] != first["conversation"]


def test_reset_forgets_the_conversation(make_client):
    client = make_client(FakeAssistant())
    old = say(client, "I feel ill").get_json()["conversation"]
    assert client.post("/api/reset", json={"conversation": old}).status_code == 204
    assert len(store_of(client)) == 0
    data = say(client, "hello again", old).get_json()
    assert data["reply"].startswith("0 earlier") and data["restarted"] is True


def test_client_cannot_choose_its_conversation_id(make_client):
    data = say(make_client(), "hello", "my-own-id").get_json()
    assert data["conversation"] != "my-own-id"


def test_conversations_expire():
    now = [0]
    store = web_app.ConversationStore(clock=lambda: now[0])
    old, _ = store.get_or_create(None)
    now[0] = web_app.CONVERSATION_SECONDS - 1
    assert store.get_or_create(old)[0] == old  # still known, and now fresh again
    now[0] += web_app.CONVERSATION_SECONDS
    assert store.get_or_create(old)[0] != old
    assert len(store) == 1


def test_oldest_conversation_is_dropped_when_full(monkeypatch):
    monkeypatch.setattr(web_app, "MAX_CONVERSATIONS", 2)
    store = web_app.ConversationStore()
    first, second = store.get_or_create(None)[0], store.get_or_create(None)[0]
    store.get_or_create(first)
    store.get_or_create(None)
    assert len(store) == 2
    assert store.get_or_create(first)[0] == first
    assert store.get_or_create(second)[0] != second


@pytest.mark.parametrize("body", [{}, [], "text", {"message": None}, {"message": ""}, {"message": "  "},
                                  {"message": 5}])
def test_unusable_messages_are_rejected(make_client, body):
    client = make_client()
    response = client.post("/api/chat", json=body)
    assert response.status_code == 400 and response.get_json()["error"]
    assert len(store_of(client)) == 0


@pytest.mark.parametrize("length", [web_app.MAX_MESSAGE_LENGTH + 1, web_app.MAX_REQUEST_BYTES])
def test_long_messages_are_rejected(make_client, length):
    response = say(make_client(), "a" * length)
    assert response.status_code == 413 and response.get_json()["error"]


def test_only_json_is_accepted(make_client):
    # Another website can make a browser send a form or plain text, but not JSON.
    for kwargs in ({"data": {"message": "hi"}},
                   {"data": '{"message": "hi"}', "content_type": "text/plain"}):
        assert make_client().post("/api/chat", **kwargs).status_code == 415


def test_unrecognized_messages_are_not_logged(make_client, isolated_exceptions_log):
    data = say(make_client(similarity=0.1), "my private problem").get_json()
    assert data["reply"] == chatbot.NOT_UNDERSTOOD_MESSAGE
    assert not isolated_exceptions_log.exists()


@pytest.mark.parametrize("command", ["/retrain", "/add_disease|x|y", "/remove_disease|Malaria"])
def test_admin_commands_do_nothing(make_client, monkeypatch, command):
    def forbidden(*args):
        raise AssertionError("an admin function was called")

    for name in ("add_disease", "remove_disease", "build_context", "reload_lookup_data"):
        monkeypatch.setattr(chatbot, name, forbidden)
    monkeypatch.setattr(chatbot.os, "remove", forbidden)
    data = say(make_client(similarity=0.1), command).get_json()
    assert data["reply"] == chatbot.NOT_UNDERSTOOD_MESSAGE


def test_crash_does_not_leak_details(make_client, monkeypatch):
    def crash(*args):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(web_app, "get_response", crash)
    response = say(make_client(), "hello")
    assert response.status_code == 500
    assert "secret detail" not in response.get_data(as_text=True)
    assert response.get_json()["error"]


def test_headers(make_client):
    response = make_client().get("/")
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]
    assert response.headers["Cache-Control"] == "no-store"
    assert "Set-Cookie" not in response.headers


def test_models_are_used_by_one_thread_at_a_time():
    active, most = [], []

    def predict():
        active.append(1)
        most.append(len(active))
        time.sleep(0.01)
        active.pop()

    model = web_app.LockedPredictor(SimpleNamespace(predict=predict))
    threads = [threading.Thread(target=model.predict) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most == [1] * 5
