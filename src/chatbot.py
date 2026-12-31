#------------------------#
# Based off
# Tensorflow 2.0 chatbot #
#   by VISHANK           #
#------------------------#

import json
import os
import random
from dataclasses import dataclass, field
from typing import Any

from claude_assistant import PRIVACY_NOTICE, AssistantUnavailable, load_assistant
from data_layer import (COMMON_NAMES, add_disease, canonical_disease_name, load_lookup_data,
                        load_severity, remove_disease)
from intent_router import IntentRouter, load_encoder
from safety import (CRISIS_MESSAGE, DENIAL_REMINDER, DISCLAIMER, EMERGENCY_MESSAGE, check_red_flags,
                    check_symptom_red_flags, remove_denials, with_disclaimer)
from symptom_model import (CLEAR_MATCH_CONFIDENCE, SYMPTOM_MODEL_PATH, build_symptom_vector,
                           load_or_train_symptom_model, load_symptom_training_data, rank_diseases)
from symptoms import extract_symptoms, load_synonyms, tokenize

conversation_history = []

# Configuration settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, "db", "intents.json")
EXCEPTIONS_PATH = os.path.join(BASE_DIR, "db", "exceptions.txt")
# Cosine similarity to the closest example pattern; not a probability.
INTENT_SIMILARITY_THRESHOLD = 0.45
# Small talk this close to an example is answered locally even when Claude is on:
# it costs nothing and the message is not sent anywhere.
SMALL_TALK_TAGS = frozenset({"greeting", "goodbye", "chatbot", "name"})
SMALL_TALK_SIMILARITY = 0.8
NOT_UNDERSTOOD_MESSAGE = "Sorry, I didn't understand you!"


@dataclass
class BotContext:
    """Everything the bot needs to answer a message: models, vocab, and lookup data."""
    router: Any
    data: dict
    disease_data: list
    symptom_data: list
    symptom_model: Any
    symptom_cols: list
    prognosis_labels: list
    synonyms: dict
    severity: dict = field(default_factory=dict)
    assistant: Any = None  # ClaudeAssistant, or None for local answers only
    log_unrecognized: bool = True  # save messages it didn't understand to exceptions.txt

def load_data():
    """Load intents.json plus the disease and treatment lookups."""
    with open(INTENTS_PATH) as file:
        data = json.load(file)
    disease_data, symptom_data = load_lookup_data()
    return data, disease_data, symptom_data

def describe_matches(symptoms_found, ranked):
    """Word the symptom-check answer according to how sure the model is."""
    readable = ', '.join(s.replace('_', ' ') for s in symptoms_found)
    options = [f"{canonical_disease_name(disease)} ({confidence:.0%})"
               for disease, confidence in ranked]
    if ranked[0][1] >= CLEAR_MATCH_CONFIDENCE:
        return (f"Based on your symptoms ({readable}), the closest match is: "
                f"{canonical_disease_name(ranked[0][0])} (confidence: {ranked[0][1]:.0%}).")
    return (f"Your symptoms ({readable}) fit several conditions, so I can't point to one. "
            f"The closest are: {', '.join(options)}. "
            "To narrow it down, send all your symptoms in one message, with any others you have.")

def find_disease_name(inp, names):
    """Return the longest known disease name mentioned in the message, or None.

    Exact words only: many disease names differ by a letter or two
    (hypo-/hyperthyroidism), so a typo match could return the wrong advice.
    """
    words = tokenize(inp)
    # Sources differ in capitalization, so aliases are resolved case-insensitively.
    known = {name.lower(): name for name in names}
    candidates = {name: name for name in names}
    candidates.update({alias: known[name.lower()] for alias, name in COMMON_NAMES.items()
                       if name.lower() in known})
    for name in sorted(candidates, key=len, reverse=True):
        target = tokenize(name)
        if any(words[i:i + len(target)] == target
               for i in range(len(words) - len(target) + 1)):
            return candidates[name]
    return None

def extract_entity_from_input(inp):
    """Extract a disease or symptom name from user input by scanning for trigger words."""
    lower = inp.lower().rstrip('?').strip()
    for trigger in ("precautions for", "treatment for", "treat", "about", "explain", "what is", "is"):
        if trigger in lower:
            candidate = lower.split(trigger, 1)[-1].strip()
            if candidate:
                return candidate.title()
    return inp.strip().title()

def check_disease_info(disease_data, disease_name):
    """Look up disease description from the loaded CSV data."""
    for name, description in disease_data:
        if disease_name.lower() in name.lower():
            return description
    return "Disease information not found."

def check_symptom_info(symptom_data, symptom_name):
    """Look up treatment precautions from the loaded CSV data."""
    for treatment, immediate, second, third, longterm in symptom_data:
        if symptom_name.lower() in treatment.lower():
            return f"Immediate: {immediate}. Next steps: {second}. Then: {third}. Long-term: {longterm}."
    return "Symptom information not found."

def update_history(conversation_history, user_input, bot_response):
    """Append an exchange to conversation history, capping at 10 entries."""
    conversation_history.append({'user': user_input, 'bot': bot_response})
    if len(conversation_history) > 10:
        conversation_history.pop(0)

def log_exception(user_input, predicted_tag):
    """Append unrecognised inputs to exceptions.txt for review."""
    with open(EXCEPTIONS_PATH, 'a') as f:
        f.write(f'{user_input}  (Predicted category: {predicted_tag})\n')

def build_router(data, disease_data, encoder):
    """Create the intent router for the current intents and disease names."""
    return IntentRouter(data, encoder, [row[0] for row in disease_data] + list(COMMON_NAMES))

def build_context():
    """Load all data and models (training the symptom model if missing)."""
    data, disease_data, symptom_data = load_data()
    X_sym, y_sym, symptom_cols, prognosis_labels = load_symptom_training_data()
    symptom_model = load_or_train_symptom_model(X_sym, y_sym, len(prognosis_labels))
    return BotContext(build_router(data, disease_data, load_encoder()), data,
                      disease_data, symptom_data,
                      symptom_model, symptom_cols, prognosis_labels, load_synonyms(),
                      load_severity(), load_assistant())

def reload_lookup_data(ctx):
    """Refresh intents and disease/precaution lookups without retraining."""
    ctx.data, ctx.disease_data, ctx.symptom_data = load_data()
    ctx.router = build_router(ctx.data, ctx.disease_data, ctx.router.encoder)

def choose_intent(tag, similarity, symptoms_found):
    """Settle the intent from the router's guess; returns (tag, understood)."""
    understood = similarity > INTENT_SIMILARITY_THRESHOLD
    if symptoms_found and not (understood and tag in ("disease_info", "symptom_info")):
        # Naming a symptom is a request to check it, however it was phrased.
        return "symptom_check", True
    return tag, understood

def ask_claude(inp, ctx, history):
    """Return Claude's reply, or None if the local pipeline should answer."""
    try:
        response, remember = ctx.assistant.reply(inp, ctx, history)
    except AssistantUnavailable as e:
        print(f"(Claude is not available: {e}. Using the local answer instead.)")
        return None
    if remember:
        update_history(history, inp, response)
    return response

def get_response(inp, ctx, history):
    """Produce the bot's reply to one user message.

    The red-flag safety checks run first and bypass the models entirely when
    they match. If Claude is on, it answers everything except clear small talk,
    and the local pipeline is the fallback. The local pipeline uses only the
    current message; history is for Claude. Health-related replies always carry
    the disclaimer.
    """
    # Emergency text is not logged and not added to history: it should not be
    # persisted.
    to_check, denied = remove_denials(inp)
    red_flag = check_red_flags(to_check)
    if red_flag:
        return red_flag.message
    symptoms_found = extract_symptoms(to_check, ctx.symptom_cols, ctx.synonyms)
    red_flag = check_symptom_red_flags(symptoms_found)
    if red_flag:
        return red_flag.message

    response = answer(inp, symptoms_found, denied, ctx, history)
    if denied and response not in (EMERGENCY_MESSAGE, CRISIS_MESSAGE):
        response = f"{response}\n{DENIAL_REMINDER}"
    return response

def answer(inp, symptoms_found, denied, ctx, history):
    """Answer a message that passed the red-flag checks, with Claude or locally."""
    tag, similarity = ctx.router.predict(inp)
    small_talk = (not symptoms_found and tag in SMALL_TALK_TAGS
                  and similarity >= SMALL_TALK_SIMILARITY)
    if ctx.assistant and inp.strip() and not small_talk:
        response = ask_claude(inp, ctx, history)
        if response is not None:
            return response

    tag, understood = choose_intent(tag, similarity, symptoms_found)
    if denied and not understood:
        # "No chest pain" is about symptoms, even though it names none to check.
        tag, understood = "symptom_check", True
    if not understood:
        if ctx.log_unrecognized:
            log_exception(inp, tag)
        return NOT_UNDERSTOOD_MESSAGE

    response = ""
    if tag == "symptom_check":
        if not symptoms_found:
            response = ("I couldn't identify any symptoms in what you described. "
                        "Try listing them, e.g. 'I have itching, skin rash, and high fever'.")
        else:
            vec = build_symptom_vector(symptoms_found, ctx.symptom_cols)
            response = describe_matches(
                symptoms_found, rank_diseases(ctx.symptom_model, vec, ctx.prognosis_labels))
    elif tag == "disease_info":
        name = find_disease_name(inp, [row[0] for row in ctx.disease_data])
        response = check_disease_info(ctx.disease_data, name or extract_entity_from_input(inp))
    elif tag == "symptom_info":
        name = find_disease_name(inp, [row[0] for row in ctx.symptom_data])
        response = check_symptom_info(ctx.symptom_data, name or extract_entity_from_input(inp))
    else:
        for tg in ctx.data["intents"]:
            if tg["tag"] == tag:
                response = random.choice(tg["responses"])

    response = with_disclaimer(response, tag)
    update_history(history, inp, response)
    return response

# (usage, description, administrative). Shown at startup and by /help.
COMMANDS = [
    ("/help", "Show this list", False),
    ("/bye", "Exit the chatbot", False),
    ("/retrain", "Retrain the symptom model and reload all data", True),
    ("/add_disease|<name>|<description>", "Add a disease to the MySQL database", True),
    ("/remove_disease|<name>", "Remove a disease from the MySQL database", True),
]

def command_help():
    """Return the list of available commands as text."""
    width = max(len(usage) for usage, _, _ in COMMANDS)
    lines = []
    for title, wanted in (("Commands:", False), ("Admin commands:", True)):
        lines.append(title)
        lines += [f"  {usage:<{width}}  {description}"
                  for usage, description, admin in COMMANDS if admin == wanted]
    return "\n".join(lines)

# Main chat function
def chat(ctx):
    """Main chatbot loop."""
    print("Welcome to TriageBot to help you with your health needs.")
    print(DISCLAIMER)
    print("If you think you are having a medical emergency, call 911 (or your local emergency number) now.")
    if ctx.assistant:
        print(PRIVACY_NOTICE)
    print(command_help())
    print("Please let us know how you are feeling!")
    while True:
        inp = input("Patient (/help for commands): ").strip()
        if inp.lower() == "/bye":
            print("Goodbye!")
            break

        elif inp.lower() == "/help":
            print(command_help())

        elif inp.lower() == "/retrain":
            if os.path.exists(SYMPTOM_MODEL_PATH):
                os.remove(SYMPTOM_MODEL_PATH)
            new_ctx = build_context()
            ctx.__dict__.update(new_ctx.__dict__)
            continue

        elif inp.lower().startswith("/add_disease"):
            parts = inp.split('|')
            if len(parts) != 3:
                print("Usage: /add_disease|disease|description")
                continue
            _, disease, description = parts
            add_disease(disease, description)
            reload_lookup_data(ctx)
            continue

        elif inp.lower().startswith("/remove_disease"):
            parts = inp.split('|')
            if len(parts) != 2:
                print("Usage: /remove_disease|disease")
                continue
            _, disease = parts
            remove_disease(disease)
            reload_lookup_data(ctx)
            continue

        elif inp.startswith("/"):
            print(f"Unknown command: {inp.split('|')[0]}")
            print(command_help())

        else:
            print(get_response(inp, ctx, conversation_history))

# Main execution
if __name__ == "__main__":
    chat(build_context())
