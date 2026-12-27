"""End-to-end tests of get_response(): safety routing, disclaimers, and model regressions."""

import numpy as np
import pandas as pd
import pytest

import chatbot
from safety import CRISIS_MESSAGE, DISCLAIMER, EMERGENCY_MESSAGE
from conftest import ExplodingModel


# --- Safety routing (stub models: fast and deterministic) ---------------------

@pytest.mark.parametrize("text, message", [
    ("I have chest pain", EMERGENCY_MESSAGE),
    ("I can't breathe", EMERGENCY_MESSAGE),
    ("I want to kill myself", CRISIS_MESSAGE),
])
def test_red_flag_bypasses_all_models(make_context, text, message):
    ctx = make_context(model=ExplodingModel(), symptom_model=ExplodingModel())
    history = []
    assert chatbot.get_response(text, ctx, history) == message


def test_red_flag_is_not_logged_or_remembered(make_context, isolated_exceptions_log):
    ctx = make_context(model=ExplodingModel())
    history = []
    chatbot.get_response("I have chest pain", ctx, history)
    assert history == []
    assert not isolated_exceptions_log.exists()


def test_symptom_check_includes_prediction_and_disclaimer(make_context):
    ctx = make_context(tag="symptom_check")
    response = chatbot.get_response("I have itching and skin rash", ctx, [])
    assert "itching" in response and "skin rash" in response
    assert ctx.prognosis_labels[0] in response
    assert response.endswith(DISCLAIMER)


def test_symptom_check_without_symptoms_still_has_disclaimer(make_context):
    ctx = make_context(tag="symptom_check")
    response = chatbot.get_response("I have something weird going on", ctx, [])
    assert "couldn't identify any symptoms" in response
    assert response.endswith(DISCLAIMER)


def test_disease_info_includes_disclaimer(make_context):
    ctx = make_context(tag="disease_info")
    response = chatbot.get_response("What is Malaria?", ctx, [])
    assert "mosquito" in response.lower()
    assert response.endswith(DISCLAIMER)


def test_symptom_info_includes_disclaimer(make_context):
    ctx = make_context(tag="symptom_info")
    response = chatbot.get_response("Treatment for Drug Reaction", ctx, [])
    assert response.startswith("Immediate:")
    assert response.endswith(DISCLAIMER)


def test_small_talk_has_no_disclaimer(make_context, intents_data):
    ctx = make_context(tag="greeting")
    response = chatbot.get_response("Hi", ctx, [])
    greetings = next(i["responses"] for i in intents_data["intents"] if i["tag"] == "greeting")
    assert response in greetings


def test_low_confidence_is_rejected_and_logged(make_context, isolated_exceptions_log):
    ctx = make_context(tag="greeting", confidence=0.5)
    history = []
    assert chatbot.get_response("blorp", ctx, history) == chatbot.NOT_UNDERSTOOD_MESSAGE
    assert history == []
    assert "blorp" in isolated_exceptions_log.read_text()


def test_successful_reply_is_added_to_history(make_context):
    ctx = make_context(tag="greeting")
    history = []
    response = chatbot.get_response("Hi", ctx, history)
    assert history == [{"user": "Hi", "bot": response}]


# --- Regression checks against the trained models on disk ---------------------

@pytest.mark.slow
def test_symptom_model_matches_dataset(symptom_model, symptom_training):
    _, _, symptom_cols, prognosis_labels = symptom_training
    assert symptom_model.input_shape[-1] == len(symptom_cols)
    assert symptom_model.output_shape[-1] == len(prognosis_labels)


@pytest.mark.slow
def test_symptom_model_accuracy_on_testing_csv(symptom_model, symptom_training):
    """Baseline regression check on the held-out Testing.csv (41 rows, one per disease)."""
    _, _, symptom_cols, prognosis_labels = symptom_training
    test_df = pd.read_csv(chatbot.TRAINING_CSV.replace("Training.csv", "Testing.csv"))
    X = test_df[symptom_cols].values.astype(np.float32)
    preds = symptom_model.predict(X, verbose=0).argmax(axis=1)
    predicted = [prognosis_labels[i] for i in preds]
    accuracy = np.mean([p == t for p, t in zip(predicted, test_df["prognosis"])])
    assert accuracy >= 0.95, f"symptom model accuracy dropped to {accuracy:.2%}"


@pytest.mark.slow
def test_intent_model_matches_current_intents(intent_model, vocab):
    """Fails if intents.json changed without retraining model.h5 (/retrain)."""
    words, labels, _, _ = vocab
    assert intent_model.input_shape[-1] == len(words)
    assert intent_model.output_shape[-1] == len(labels)


@pytest.mark.slow
@pytest.mark.parametrize("text, tag", [
    ("Hi", "greeting"),
    ("Goodbye", "goodbye"),
    ("I have itching and fever", "symptom_check"),
    ("What is Malaria?", "disease_info"),
])
def test_intent_model_classifies_training_patterns(intent_model, vocab, text, tag):
    words, labels, _, _ = vocab
    probs = intent_model.predict(chatbot.bag_of_words(f" User: {text}", words), verbose=0)[0]
    assert labels[int(np.argmax(probs))] == tag
