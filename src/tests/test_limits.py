"""Tests for the rate limits and the cap on Claude."""

import threading

import pytest

from claude_assistant import AssistantUnavailable
from limits import LimitedAssistant, RateLimiter, visitor_key


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def test_limit_applies_per_key_and_wears_off(clock):
    limiter = RateLimiter([(2, 60)], clock)
    assert [limiter.allow("a") for _ in range(3)] == [True, True, False]
    assert limiter.allow("b")
    clock.now = 60
    assert limiter.allow("a")


def test_every_rule_applies(clock):
    limiter = RateLimiter([(1, 10), (2, 100)], clock)
    allowed = []
    for clock.now in (0, 5, 10, 20, 99, 100):
        allowed.append(limiter.allow("a"))
    assert allowed == [True, False, True, False, False, True]


def test_refused_messages_do_not_extend_the_wait(clock):
    limiter = RateLimiter([(1, 60)], clock)
    limiter.allow("a")
    for clock.now in range(1, 60):
        assert not limiter.allow("a")
    clock.now = 60
    assert limiter.allow("a")


def test_old_visitors_are_forgotten(clock):
    limiter = RateLimiter([(5, 60)], clock)
    for number in range(100):
        limiter.allow(number)
    clock.now = 60
    limiter.allow("new")
    assert len(limiter) == 1


@pytest.mark.parametrize("first, second, same", [
    ("192.0.2.1", "192.0.2.1", True),
    ("192.0.2.1", "192.0.2.2", False),
    ("::ffff:192.0.2.1", "192.0.2.1", True),
    ("2001:db8:0:1::1", "2001:db8:0:1:ffff::9", True),
    ("2001:db8:0:1::1", "2001:db8:0:2::1", False),
    (None, "nonsense", True),
])
def test_visitor_key(first, second, same):
    assert (visitor_key(first) == visitor_key(second)) == same


class SlowAssistant:
    def __init__(self):
        self.started, self.finish = threading.Event(), threading.Event()

    def reply(self, inp, ctx, history):
        self.started.set()
        assert self.finish.wait(5)
        return "answer", True


def test_claude_daily_limit(clock):
    inner = SlowAssistant()
    inner.finish.set()
    assistant = LimitedAssistant(inner, messages_per_day=1, at_once=5, clock=clock)
    assert assistant.reply("x", None, []) == ("answer", True)
    with pytest.raises(AssistantUnavailable):
        assistant.reply("x", None, [])
    clock.now = 24 * 60 * 60
    assert assistant.reply("x", None, []) == ("answer", True)


def test_claude_calls_at_once():
    inner = SlowAssistant()
    assistant = LimitedAssistant(inner, messages_per_day=10, at_once=1)
    thread = threading.Thread(target=assistant.reply, args=("x", None, []))
    thread.start()
    assert inner.started.wait(5)
    with pytest.raises(AssistantUnavailable):
        assistant.reply("x", None, [])
    inner.finish.set()
    thread.join()
    assert assistant.reply("x", None, []) == ("answer", True)  # the slot is free again
