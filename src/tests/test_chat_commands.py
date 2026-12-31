"""Tests for the command handling in the chat() loop."""

from types import SimpleNamespace

import pytest

import chatbot


@pytest.fixture
def run_chat(monkeypatch, capsys):
    """Feed lines to chat() and return what it printed after the welcome text."""
    def _run(*lines):
        inputs = iter([*lines, "/bye"])

        def fake_input(prompt):
            return next(inputs)

        monkeypatch.setattr("builtins.input", fake_input)
        # Commands must never reach the models.
        monkeypatch.setattr(chatbot, "get_response", lambda *args: "BOT REPLY")
        chatbot.chat(ctx=SimpleNamespace(assistant=None))
        return capsys.readouterr().out.split("how you are feeling!\n", 1)

    return _run


def test_commands_are_listed_at_startup(run_chat):
    welcome, _ = run_chat()
    for usage, description, _ in chatbot.COMMANDS:
        assert usage in welcome and description in welcome


@pytest.mark.parametrize("text", ["/help", "/HELP", "  /help  "])
def test_help_lists_commands(run_chat, text):
    _, output = run_chat(text)
    assert output == f"{chatbot.command_help()}\nGoodbye!\n"


def test_unknown_command_shows_help(run_chat):
    _, output = run_chat("/hlep")
    assert output.startswith("Unknown command: /hlep\nCommands:")
    assert "BOT REPLY" not in output


@pytest.mark.parametrize("text", ["/add_disease", "/remove_disease"])
def test_incomplete_admin_command_shows_usage(run_chat, text):
    _, output = run_chat(text)
    assert output.startswith(f"Usage: {text}|")


def test_ordinary_text_reaches_the_bot(run_chat):
    _, output = run_chat("I have a headache")
    assert output.startswith("BOT REPLY")
