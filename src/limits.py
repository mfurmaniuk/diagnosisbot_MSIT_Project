"""Limits for the web app: how often one visitor, and all of them, may use it.

Counts are kept in memory, so they start again when the app restarts and are
only right while the app runs as one process.
"""

import ipaddress
import threading
import time
from collections import OrderedDict, deque

from claude_assistant import AssistantUnavailable


class RateLimiter:
    """Allows each key at most `count` uses in any `seconds`, for every rule."""

    def __init__(self, rules, clock=time.monotonic):
        self._rules = rules
        self._longest = max(seconds for _, seconds in rules)
        self._clock = clock
        self._lock = threading.Lock()
        self._uses = OrderedDict()  # least recently used key first

    def allow(self, key):
        """Count a use and return True, or return False if a limit was reached."""
        with self._lock:
            now = self._clock()
            # Forget visitors as soon as they no longer matter.
            while self._uses:
                oldest = next(iter(self._uses))
                if now - self._uses[oldest][-1] < self._longest:
                    break
                del self._uses[oldest]
            uses = self._uses.get(key, deque())
            while uses and now - uses[0] >= self._longest:
                uses.popleft()
            for count, seconds in self._rules:
                if sum(now - used < seconds for used in uses) >= count:
                    return False
            uses.append(now)
            self._uses[key] = uses
            self._uses.move_to_end(key)
            return True

    def __len__(self):
        return len(self._uses)


def visitor_key(address):
    """Return what counts as one visitor: an IPv4 address or an IPv6 /64 network.

    One home or phone usually has a whole /64 and could use a new address each time.
    """
    try:
        ip = ipaddress.ip_address(address or "")
    except ValueError:
        return "unknown"
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.version == 6:
        return str(ipaddress.ip_network((ip.packed[:8] + bytes(8), 64)))
    return str(ip)


class LimitedAssistant:
    """Caps the use of Claude. Over the cap, the local pipeline answers instead."""

    def __init__(self, assistant, messages_per_day, at_once, clock=time.monotonic):
        self._assistant = assistant
        self._limiter = RateLimiter([(messages_per_day, 24 * 60 * 60)], clock)
        self._slots = threading.Semaphore(at_once)

    def reply(self, inp, ctx, history):
        if not self._slots.acquire(blocking=False):
            raise AssistantUnavailable("too many messages are being answered at once")
        try:
            if not self._limiter.allow("everyone"):
                raise AssistantUnavailable("the daily limit was reached")
            return self._assistant.reply(inp, ctx, history)
        finally:
            self._slots.release()
