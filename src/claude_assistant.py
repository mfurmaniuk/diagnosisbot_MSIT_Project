"""Optional conversational layer: Claude explains what the local tools return.

Off unless TRIAGEBOT_ASSISTANT=claude, because it sends the user's messages to
Anthropic's API. safety.py always runs first, so messages it catches are never
sent. Claude chooses which tools to call and words the answer; the symptom
model and the disease data stay local, and emergency texts are fixed.
"""

import json
import os

import anthropic

from data_layer import COMMON_NAMES, canonical_disease_name
from safety import (CRISIS_MESSAGE, DISCLAIMER, EMERGENCY_MESSAGE, check_symptom_red_flags,
                    urgency_advice, with_disclaimer)
from symptom_model import CLEAR_MATCH_CONFIDENCE, build_symptom_vector, rank_diseases
from symptoms import tokenize

DEFAULT_MODEL = "claude-opus-5-6"
EFFORT = "medium"
MAX_TOKENS = 8000
MAX_REQUESTS_PER_MESSAGE = 5
TIMEOUT_SECONDS = 60
# Lets the API retry a wrongly declined request on another Claude model.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

PRIVACY_NOTICE = ("Claude is on: your messages are sent to Anthropic's API to be answered. "
                  "Please leave out names and other identifying details. "
                  "TriageBot does not ask for your name or add any identifying details "
                  "to your messages.")

SYSTEM_PROMPT = """\
You are TriageBot, a chatbot that helps people make sense of their symptoms. \
You are not a doctor and never diagnose.

Medical facts come only from your tools. Do not add conditions, causes, treatments, medicines \
or doses from your own knowledge, even if asked. If the tools do not cover something, say so \
and suggest a doctor or pharmacist. General advice to see a professional is always fine.

- When the person describes symptoms, call check_symptoms with every symptom they have now, \
including those from earlier messages. Leave out symptoms they say they do not have, and ones \
that only someone else has unless they are asking about that person.
- If the description is too vague to match any listed symptom, ask one short question instead.
- When they ask about a disease, or about treating it, call lookup_disease.
- If the person may be in immediate danger, or mentions suicide or self-harm, call \
show_emergency_message at once, without checking anything else. When unsure, call it. Judge \
this by what the person tells you, never by which conditions check_symptoms lists.
- If common symptoms could have a serious cause but the person has described no warning sign, \
ask about the specific warning signs, and say to call emergency services if they have any. If \
they then confirm one, call show_emergency_message.

About check_symptoms results: the percentages say how well the symptoms fit each condition in \
a small dataset. They are not the chance of having it, and they ignore how common a condition \
is, so rare, serious conditions can rank too high. Say so plainly when a serious condition is \
listed. When clear_match is false, present the results as several possibilities, name the \
percentages, and ask about other symptoms. Always pass on when_to_see_a_doctor. You may advise \
seeing a doctor sooner than it says, never later, and never call symptoms harmless: the \
severity numbers are rough.

Treatment steps come from the same dataset. Pass them on as general information, not \
instructions.

Write plain text without Markdown, calm and kind, usually two to five sentences. A disclaimer \
is added after your reply, so do not write one. Stay on health topics."""


class AssistantUnavailable(Exception):
    """Claude could not answer; the caller should use the local pipeline."""


class ToolInputError(ValueError):
    """The tool input was not usable. The text is sent back to Claude."""


class FixedReply(Exception):
    """Ends the turn with a fixed safety text instead of Claude's words."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message


def _readable(column):
    return " ".join(tokenize(column))


def _symptom_columns(ctx):
    """Return {readable name: Training.csv column}."""
    return {_readable(col): col for col in ctx.symptom_cols}


def _disease_names(ctx):
    return sorted({row[0] for row in ctx.disease_data} | {row[0] for row in ctx.symptom_data})


def build_tools(ctx):
    """Describe the local tools, limited to the symptoms and diseases in the data."""
    return [
        {
            "name": "check_symptoms",
            "description": "Compare the person's current symptoms with the conditions in the "
                           "dataset. Returns the closest conditions, a rough severity for "
                           "each symptom, from 1 to 7 (severe), and when to see a doctor.",
            "input_schema": {
                "type": "object",
                "properties": {"symptoms": {
                    "type": "array",
                    "items": {"type": "string", "enum": sorted(_symptom_columns(ctx))},
                    "description": "Every symptom the person has, as the closest listed names.",
                }},
                "required": ["symptoms"],
                "additionalProperties": False,
            },
        },
        {
            "name": "lookup_disease",
            "description": "Get the description and treatment steps stored for one disease.",
            "input_schema": {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": _disease_names(ctx)}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
        {
            "name": "show_emergency_message",
            "description": "Show the person a fixed message with emergency contacts and end the "
                           "turn. Use 'medical' for a possible medical emergency and 'crisis' "
                           "for suicidal thoughts or self-harm.",
            "input_schema": {
                "type": "object",
                "properties": {"kind": {"type": "string", "enum": ["medical", "crisis"]}},
                "required": ["kind"],
                "additionalProperties": False,
            },
        },
    ]


def check_symptoms(ctx, symptoms):
    columns = _symptom_columns(ctx)
    if not isinstance(symptoms, list) or not symptoms:
        raise ToolInputError("Give at least one symptom.")
    unknown = [s for s in symptoms if not isinstance(s, str) or s not in columns]
    known = [columns[s] for s in symptoms if s not in unknown]
    # Checked before anything else, so that a bad name cannot hide an emergency.
    red_flag = check_symptom_red_flags(known)
    if red_flag:
        raise FixedReply(red_flag.message)
    if unknown:
        raise ToolInputError(f"Not in the symptom list: {unknown}")
    ranked = rank_diseases(ctx.symptom_model, build_symptom_vector(known, ctx.symptom_cols),
                           ctx.prognosis_labels)
    return {
        "clear_match": ranked[0][1] >= CLEAR_MATCH_CONFIDENCE,
        "closest_conditions": [{"name": canonical_disease_name(name), "fit": f"{fit:.0%}"}
                               for name, fit in ranked],
        "severity": {s: ctx.severity.get(s) for s in symptoms},
        "when_to_see_a_doctor": urgency_advice(known, ctx.severity),
    }


def lookup_disease(ctx, name):
    if not isinstance(name, str):
        raise ToolInputError("Give the name of one disease.")
    aliases = {alias.lower(): disease for alias, disease in COMMON_NAMES.items()}
    # Exact names only: hypo- and hyperthyroidism differ by two letters.
    wanted = canonical_disease_name(aliases.get(name.lower(), name)).lower()
    description = next((row[1] for row in ctx.disease_data if row[0].lower() == wanted), None)
    steps = next((row[1:] for row in ctx.symptom_data if row[0].lower() == wanted), None)
    if description is None and steps is None:
        raise ToolInputError(f"No disease named {name!r} in the data.")
    return {
        "name": name,
        "description": description or "not in the data",
        "treatment_steps": [str(step) for step in steps] if steps else "not in the data",
    }


def show_emergency_message(ctx, kind):
    # Anything but an exact "crisis" gets the general emergency text.
    raise FixedReply(CRISIS_MESSAGE if kind == "crisis" else EMERGENCY_MESSAGE)


_TOOLS = {
    "check_symptoms": (check_symptoms, "symptoms"),
    "lookup_disease": (lookup_disease, "name"),
    "show_emergency_message": (show_emergency_message, "kind"),
}


def run_tool(ctx, block):
    """Run one tool_use block and return its tool_result."""
    result = {"type": "tool_result", "tool_use_id": block.id}
    try:
        if block.name not in _TOOLS:
            raise ToolInputError(f"There is no tool named {block.name!r}.")
        function, argument = _TOOLS[block.name]
        tool_input = block.input if isinstance(block.input, dict) else {}
        result["content"] = json.dumps(function(ctx, tool_input.get(argument)))
    except ToolInputError as e:
        result.update(content=str(e), is_error=True)
    return result


def build_messages(inp, history):
    """Turn the chat history into API messages, text only.

    Tool calls and thinking blocks from earlier turns are left out. They are only
    valid in an unchanged conversation, and update_history() drops old turns.
    """
    messages = []
    for exchange in history:
        reply = exchange["bot"].replace(DISCLAIMER, "").strip()
        messages += [{"role": "user", "content": exchange["user"]},
                     {"role": "assistant", "content": reply}]
    return messages + [{"role": "user", "content": inp}]


class ClaudeAssistant:
    """Answers one message at a time with Claude and the local tools."""

    def __init__(self, client=None, model=None):
        self.client = client or anthropic.Anthropic(timeout=TIMEOUT_SECONDS, max_retries=1)
        self.model = model or os.getenv("TRIAGEBOT_CLAUDE_MODEL") or DEFAULT_MODEL

    def reply(self, inp, ctx, history):
        """Return (response, remember). Emergency texts must not be remembered.

        Raises AssistantUnavailable if Claude cannot give a complete answer.
        """
        tools = build_tools(ctx)
        messages = build_messages(inp, history)
        try:
            for _ in range(MAX_REQUESTS_PER_MESSAGE):
                response = self._request(tools, messages)
                if response.stop_reason == "end_turn":
                    text = "".join(b.text for b in response.content if b.type == "text").strip()
                    if not text:
                        raise AssistantUnavailable("it sent an empty answer")
                    return with_disclaimer(text, "symptom_check"), True
                if response.stop_reason != "tool_use":
                    # Cut off or declined: neither the text nor the calls can be used.
                    raise AssistantUnavailable(f"it stopped early ({response.stop_reason})")
                calls = [b for b in response.content if b.type == "tool_use"]
                # An emergency wins over any other tool called alongside it.
                calls.sort(key=lambda b: b.name != "show_emergency_message")
                results = [run_tool(ctx, block) for block in calls]
                messages += [{"role": "assistant", "content": response.content},
                             {"role": "user", "content": results}]
        except FixedReply as fixed:
            return fixed.message, False
        raise AssistantUnavailable("it needed too many steps")

    def _request(self, tools, messages):
        try:
            return self.client.beta.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                # Caches the tools and the system prompt, which never change in a chat.
                system=[{"type": "text", "text": SYSTEM_PROMPT,
                         "cache_control": {"type": "ephemeral"}}],
                output_config={"effort": EFFORT},
                tools=tools,
                messages=messages,
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as e:
            raise AssistantUnavailable("the API key was rejected; check ANTHROPIC_API_KEY") from e
        except anthropic.PermissionDeniedError as e:
            raise AssistantUnavailable("the API key is not allowed to do this") from e
        except anthropic.NotFoundError as e:
            raise AssistantUnavailable(f"the model {self.model!r} was not found") from e
        except anthropic.RateLimitError as e:
            raise AssistantUnavailable("the rate limit was reached") from e
        except anthropic.APIStatusError as e:
            raise AssistantUnavailable(f"the API returned error {e.status_code}") from e
        except anthropic.APIConnectionError as e:
            raise AssistantUnavailable("the API could not be reached") from e
        except anthropic.AnthropicError as e:
            raise AssistantUnavailable("the API client failed; check ANTHROPIC_API_KEY") from e


def load_assistant():
    """Return a ClaudeAssistant if TRIAGEBOT_ASSISTANT=claude, otherwise None."""
    setting = os.getenv("TRIAGEBOT_ASSISTANT", "off").strip().lower() or "off"
    if setting not in ("off", "claude"):
        raise ValueError(f"TRIAGEBOT_ASSISTANT must be 'off' or 'claude', not {setting!r}")
    if setting == "off":
        return None
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("TRIAGEBOT_ASSISTANT is 'claude' but ANTHROPIC_API_KEY is not set; "
              "using local answers only.")
        return None
    return ClaudeAssistant()
