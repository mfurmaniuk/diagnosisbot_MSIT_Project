#------------------------#
# Based off
# Tensorflow 2.0 chatbot #
#   by VISHANK           #
#------------------------#

import json
import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from tensorflow import keras

from data_layer import (COMMON_NAMES, add_disease, canonical_disease_name, load_lookup_data,
                        remove_disease)
from intent_router import IntentRouter, load_encoder
from safety import DISCLAIMER, check_red_flags, check_symptom_red_flags, with_disclaimer
from symptoms import extract_symptoms, load_synonyms, tokenize

conversation_history = []

# Configuration settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, "db", "intents.json")
EXCEPTIONS_PATH = os.path.join(BASE_DIR, "db", "exceptions.txt")
TRAINING_CSV = os.path.join(BASE_DIR, "db", "source_data", "chatbot-symptom-checker", "Training.csv")
SYMPTOM_MODEL_PATH = os.path.join(BASE_DIR, "symptom_model.h5")
# Cosine similarity to the closest example pattern; not a probability.
INTENT_SIMILARITY_THRESHOLD = 0.45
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

def load_data():
    """Load intents.json plus the disease and treatment lookups."""
    with open(INTENTS_PATH) as file:
        data = json.load(file)
    disease_data, symptom_data = load_lookup_data()
    return data, disease_data, symptom_data

def load_symptom_training_data():
    """Load binary symptom features and disease labels from Training.csv."""
    df = pd.read_csv(TRAINING_CSV)
    symptom_cols = [c for c in df.columns if c != 'prognosis']
    X = df[symptom_cols].values.astype(np.float32)
    prognosis_labels = sorted(df['prognosis'].unique().tolist())
    y_idx = np.array([prognosis_labels.index(p) for p in df['prognosis']])
    y = np.zeros((len(y_idx), len(prognosis_labels)), dtype=np.float32)
    y[np.arange(len(y_idx)), y_idx] = 1
    return X, y, symptom_cols, prognosis_labels

def create_symptom_model(input_shape, output_shape):
    """Build a classifier: binary symptom vector → disease label."""
    model = keras.Sequential([
        keras.layers.InputLayer(shape=(input_shape,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(output_shape, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def load_or_train_symptom_model(X, y, output_shape):
    """Load symptom_model.h5 if it exists, otherwise train and save it."""
    try:
        return keras.models.load_model(SYMPTOM_MODEL_PATH)
    except Exception:
        model = create_symptom_model(X.shape[1], output_shape)
        model.fit(X, y, epochs=100, batch_size=32, validation_split=0.1)
        model.save(SYMPTOM_MODEL_PATH)
        return model

def build_symptom_vector(symptoms_found, symptom_cols):
    """Convert matched symptom column names into a binary feature vector."""
    vec = np.zeros((1, len(symptom_cols)), dtype=np.float32)
    for sym in symptoms_found:
        if sym in symptom_cols:
            vec[0, symptom_cols.index(sym)] = 1
    return vec

def predict_disease_from_symptoms(symptom_model, symptom_vector, prognosis_labels):
    """Return (disease_name, confidence) for the top prediction."""
    results = symptom_model.predict(symptom_vector, verbose=0)[0]
    idx = int(np.argmax(results))
    return prognosis_labels[idx], float(results[idx])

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
                      symptom_model, symptom_cols, prognosis_labels, load_synonyms())

def reload_lookup_data(ctx):
    """Refresh intents and disease/precaution lookups without retraining."""
    ctx.data, ctx.disease_data, ctx.symptom_data = load_data()
    ctx.router = build_router(ctx.data, ctx.disease_data, ctx.router.encoder)

def route(inp, symptoms_found, router):
    """Pick the intent for a message; returns (tag, understood)."""
    tag, similarity = router.predict(inp)
    understood = similarity > INTENT_SIMILARITY_THRESHOLD
    if symptoms_found and not (understood and tag in ("disease_info", "symptom_info")):
        # Naming a symptom is a request to check it, however it was phrased.
        return "symptom_check", True
    return tag, understood

def get_response(inp, ctx, history):
    """Produce the bot's reply to one user message.

    The red-flag safety checks run first and bypass the models entirely when
    they match. Only the current message is used for routing; history is kept
    for the conversational layer planned in Phase 3. Health-related replies
    always carry the disclaimer.
    """
    # Emergency text is not logged and not added to history: it should not be
    # persisted.
    red_flag = check_red_flags(inp)
    if red_flag:
        return red_flag.message
    symptoms_found = extract_symptoms(inp, ctx.symptom_cols, ctx.synonyms)
    red_flag = check_symptom_red_flags(symptoms_found)
    if red_flag:
        return red_flag.message

    tag, understood = route(inp, symptoms_found, ctx.router)
    if not understood:
        log_exception(inp, tag)
        return NOT_UNDERSTOOD_MESSAGE

    response = ""
    if tag == "symptom_check":
        if not symptoms_found:
            response = ("I couldn't identify any symptoms in what you described. "
                        "Try listing them, e.g. 'I have itching, skin rash, and high fever'.")
        else:
            vec = build_symptom_vector(symptoms_found, ctx.symptom_cols)
            disease, confidence = predict_disease_from_symptoms(
                ctx.symptom_model, vec, ctx.prognosis_labels)
            readable = ', '.join(s.replace('_', ' ') for s in symptoms_found)
            response = (f"Based on your symptoms ({readable}), "
                        f"the closest match is: {canonical_disease_name(disease)} "
                        f"(confidence: {confidence:.0%}).")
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

# Main chat function
def chat(ctx):
    """Main chatbot loop."""
    print("Welcome to TriageBot to help you with your health needs.")
    print(DISCLAIMER)
    print("If you think you are having a medical emergency, call 911 (or your local emergency number) now.")
    print("Please let us know how you are feeling (type /bye to stop or /retrain to retrain)!")
    print("You may also /add_disease or /remove_disease to update the base data.")
    while True:
        inp = input("Patient: ")
        if inp.lower() == "/bye":
            print("Goodbye!")
            break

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

        else:
            print(get_response(inp, ctx, conversation_history))

# Main execution
if __name__ == "__main__":
    chat(build_context())
