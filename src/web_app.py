"""Web version of TriageBot: a small Flask app around get_response().

Run it with `python src/web_app.py` and open http://127.0.0.1:8000.

There are no accounts and no cookies. Each open page has its own conversation
under a random id. Conversations are health-related, so they are kept in memory
only and never written to disk. This means the app must run as one process;
threads are fine.

The admin commands are not available here: only get_response() can be reached.
"""

import os
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from chatbot import build_context, get_response
from claude_assistant import PRIVACY_NOTICE
from limits import LimitedAssistant, RateLimiter, visitor_key
from safety import (CRISIS_MESSAGE, DISCLAIMER, EMERGENCY_MESSAGE, check_red_flags,
                    remove_denials)

DEFAULT_HOST = "127.0.0.1"  # this computer only
DEFAULT_PORT = 8000
THREADS = 8
MAX_MESSAGE_LENGTH = 2000
MAX_REQUEST_BYTES = 16 * 1024
MAX_CONVERSATIONS = 200
CONVERSATION_SECONDS = 30 * 60
# (messages, seconds) for one visitor
VISITOR_LIMITS = [(10, 60), (100, 60 * 60)]
DEFAULT_CLAUDE_MESSAGES_PER_DAY = 200  # for all visitors together
# Claude can take a minute. The other threads stay free for local and emergency replies.
CLAUDE_CALLS_AT_ONCE = THREADS - 3

IF_EMERGENCY = "If this is an emergency, call 911 (or your local emergency number) now."
LOG_NOTICE = ("To improve TriageBot, messages it does not understand are saved. Numbers, and all "
              "words that are not on a fixed list of common and medical words, are removed first.")


@dataclass
class Conversation:
    last_used: float
    history: list = field(default_factory=list)
    # Held while a message is answered: one at a time per conversation.
    lock: threading.Lock = field(default_factory=threading.Lock)


class ConversationStore:
    """Conversations in memory, dropped after a time without messages."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._items = OrderedDict()  # least recently used first

    def get_or_create(self, conversation_id):
        """Return (id, conversation). An unknown or expired id gets a new one."""
        with self._lock:
            now = self._clock()
            while self._items:
                oldest = next(iter(self._items.values()))
                if now - oldest.last_used < CONVERSATION_SECONDS:
                    break
                self._items.popitem(last=False)
            if conversation_id not in self._items:
                # Never adopt an id chosen by the client.
                conversation_id = secrets.token_urlsafe(32)
                self._items[conversation_id] = Conversation(now)
                if len(self._items) > MAX_CONVERSATIONS:
                    self._items.popitem(last=False)
            conversation = self._items[conversation_id]
            conversation.last_used = now
            self._items.move_to_end(conversation_id)
            return conversation_id, conversation

    def delete(self, conversation_id):
        with self._lock:
            self._items.pop(conversation_id, None)

    def __len__(self):
        return len(self._items)


class LockedPredictor:
    """Lets one thread at a time use a model: neither one is safe to share."""

    def __init__(self, model):
        self._model = model
        self._lock = threading.Lock()

    def predict(self, *args, **kwargs):
        with self._lock:
            return self._model.predict(*args, **kwargs)


def error(message, status):
    return jsonify(error=message), status


def refuse(message, reason, status, conversation_id):
    """Turn a message away, unless it describes an emergency.

    Only the quick phrase check runs here, so that refusing stays cheap.
    """
    red_flag = check_red_flags(remove_denials(message)[0])
    if red_flag:
        return jsonify(reply=red_flag.message, urgent=True, conversation=conversation_id,
                       restarted=False)
    return error(f"{reason} {IF_EMERGENCY}", status)


def read_settings():
    """Read the web settings from the environment (src/.env is loaded by data_layer)."""
    logging = (os.getenv("TRIAGEBOT_WEB_LOG") or "off").strip().lower()
    if logging not in ("on", "off"):
        raise ValueError(f"TRIAGEBOT_WEB_LOG must be 'on' or 'off', not {logging!r}")
    host = os.getenv("TRIAGEBOT_WEB_HOST") or DEFAULT_HOST
    names = {"localhost", "127.0.0.1", "[::1]", host}
    names.update(filter(None, map(str.strip,
                                  (os.getenv("TRIAGEBOT_WEB_NAMES") or "").split(","))))
    return {
        "host": host,
        "port": int(os.getenv("TRIAGEBOT_WEB_PORT") or DEFAULT_PORT),
        "names": sorted(names),
        "log": logging == "on",
        "claude_per_day": int(os.getenv("TRIAGEBOT_CLAUDE_DAILY_LIMIT")
                              or DEFAULT_CLAUDE_MESSAGES_PER_DAY),
    }


def create_app(ctx=None):
    """Build the Flask app. Loads the models unless a BotContext is given."""
    settings = read_settings()
    ctx = ctx or build_context()
    ctx = replace(ctx, router=LockedPredictor(ctx.router),
                  symptom_model=LockedPredictor(ctx.symptom_model),
                  assistant=ctx.assistant and LimitedAssistant(
                      ctx.assistant, settings["claude_per_day"], CLAUDE_CALLS_AT_ONCE),
                  log_misunderstood=settings["log"])
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    # Other names are refused. Otherwise a website could point its own name at
    # this computer and use the app through the visitor's browser.
    app.config["TRUSTED_HOSTS"] = settings["names"]
    limiter = RateLimiter(VISITOR_LIMITS)
    store = app.extensions["conversations"] = ConversationStore()

    def read_body():
        """Return the JSON object and the conversation id in it.

        Requiring a JSON content type also stops other websites from posting
        here through a visitor's browser.
        """
        body = request.get_json()
        body = body if isinstance(body, dict) else {}
        conversation_id = body.get("conversation")
        return body, conversation_id if isinstance(conversation_id, str) else None

    @app.get("/")
    def index():
        return render_template("index.html", disclaimer=DISCLAIMER,
                               privacy_notice=PRIVACY_NOTICE if ctx.assistant else None,
                               log_notice=LOG_NOTICE if ctx.log_misunderstood else None)

    @app.post("/api/chat")
    def chat():
        body, requested_id = read_body()
        message = body.get("message")
        if not isinstance(message, str) or not message.strip():
            return error("Please type a message.", 400)
        if len(message) > MAX_MESSAGE_LENGTH:
            return refuse(message, f"Please keep your message under {MAX_MESSAGE_LENGTH} "
                          "characters.", 413, requested_id)
        if not limiter.allow(visitor_key(request.remote_addr)):
            return refuse(message, "You have sent a lot of messages. Please wait a while and "
                          "try again.", 429, requested_id)
        conversation_id, conversation = store.get_or_create(requested_id)
        # Waiting here would let one visitor use up all threads.
        if not conversation.lock.acquire(blocking=False):
            return refuse(message, "Your previous message is still being answered.", 429,
                          requested_id)
        try:
            reply = get_response(message.strip(), ctx, conversation.history)
        finally:
            conversation.lock.release()
        return jsonify(
            reply=reply,
            urgent=reply in (EMERGENCY_MESSAGE, CRISIS_MESSAGE),
            conversation=conversation_id,
            # Tells the page that its earlier messages are no longer known.
            restarted=requested_id is not None and conversation_id != requested_id,
        )

    @app.post("/api/reset")
    def reset():
        store.delete(read_body()[1])
        return "", 204

    @app.errorhandler(HTTPException)
    def http_error(e):
        if request.path.startswith("/api/"):
            too_large = e.code == 413  # not read, so not checked for an emergency
            return error(f"{e.description} {IF_EMERGENCY}" if too_large else e.description, e.code)
        return e

    @app.after_request
    def add_headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        return response

    return app


if __name__ == "__main__":
    from waitress import serve

    app = create_app()  # also loads src/.env
    settings = read_settings()
    host, port = settings["host"], settings["port"]
    print(f"TriageBot is running at http://{host}:{port} (press Ctrl+C to stop)")
    serve(app, host=host, port=port, threads=THREADS)
