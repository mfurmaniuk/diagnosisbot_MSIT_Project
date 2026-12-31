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


def test_unrecognized_messages_are_not_logged(make_client, isolated_log):
    data = say(make_client(similarity=0.1), "my private problem").get_json()
    assert data["reply"] == chatbot.NOT_UNDERSTOOD_MESSAGE
    assert not isolated_log.exists()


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


# --- Limits -------------------------------------------------------------------

def test_visitor_is_limited_but_still_gets_the_emergency_message(make_client):
    client = make_client()
    count = web_app.VISITOR_LIMITS[0][0]
    replies = [say(client, "I have itching") for _ in range(count + 1)]
    assert [r.status_code for r in replies] == [200] * count + [429]
    assert "911" in replies[-1].get_json()["error"]

    first = replies[0].get_json()["conversation"]
    for message, expected in (("I have chest pain", EMERGENCY_MESSAGE),
                              ("I want to die", CRISIS_MESSAGE)):
        data = say(client, message, first).get_json()
        assert data["reply"] == expected and data["urgent"] is True
        assert data["conversation"] == first
    # A plain denial is not an emergency here either.
    assert say(client, "I have no chest pain").status_code == 429


def test_visitors_do_not_limit_each_other(make_client):
    client = make_client()
    for _ in range(web_app.VISITOR_LIMITS[0][0] + 1):
        last = say(client, "I have itching")
    assert last.status_code == 429
    other = client.post("/api/chat", json={"message": "I have itching"},
                        environ_base={"REMOTE_ADDR": "192.0.2.7"})
    assert other.status_code == 200


def test_long_emergency_message_still_gets_the_emergency_message(make_client):
    data = say(make_client(), "a " * web_app.MAX_MESSAGE_LENGTH + "I have chest pain").get_json()
    assert data["reply"] == EMERGENCY_MESSAGE


def test_only_one_message_at_a_time_per_conversation(make_client):
    client = make_client()
    conversation_id, conversation = store_of(client).get_or_create(None)
    with conversation.lock:
        assert say(client, "I have itching", conversation_id).status_code == 429
        data = say(client, "I have chest pain", conversation_id).get_json()
        assert data["reply"] == EMERGENCY_MESSAGE
    assert say(client, "I have itching", conversation_id).status_code == 200


def test_conversation_is_usable_after_a_crash(make_client, monkeypatch):
    client = make_client()
    conversation = say(client, "I have itching").get_json()["conversation"]
    with monkeypatch.context() as patch:
        patch.setattr(web_app, "get_response", lambda *args: 1 / 0)
        assert say(client, "I have itching", conversation).status_code == 500
    assert say(client, "I have itching", conversation).status_code == 200


def test_local_answers_after_the_daily_claude_limit(make_client, monkeypatch):
    monkeypatch.setenv("TRIAGEBOT_CLAUDE_DAILY_LIMIT", "1")
    client = make_client(FakeAssistant())
    assert "earlier" in say(client, "I have itching").get_json()["reply"]
    data = say(client, "I have itching").get_json()
    assert "itching" in data["reply"] and DISCLAIMER in data["reply"]


# --- Settings -----------------------------------------------------------------

def test_unknown_host_names_are_refused(make_client, monkeypatch):
    def status(client, name):
        return client.get("/", headers={"Host": name}).status_code

    client = make_client()
    assert status(client, "evil.example") == 400
    assert status(client, "localhost:8000") == status(client, "127.0.0.1:8000") == 200
    monkeypatch.setenv("TRIAGEBOT_WEB_NAMES", "bot.example, other.example")
    assert status(make_client(), "other.example") == 200


def test_web_log_is_optional_and_announced(make_client, monkeypatch, isolated_log):
    assert "not understand are saved" not in make_client().get("/").get_data(as_text=True)
    monkeypatch.setenv("TRIAGEBOT_WEB_LOG", "on")
    client = make_client(similarity=0.1)
    assert "not understand are saved" in client.get("/").get_data(as_text=True)
    say(client, "Jane blorp")
    assert '"text": "_ _"' in isolated_log.read_text()


def test_bad_web_log_setting_is_an_error(make_client, monkeypatch):
    monkeypatch.setenv("TRIAGEBOT_WEB_LOG", "yes")
    with pytest.raises(ValueError):
        make_client()
