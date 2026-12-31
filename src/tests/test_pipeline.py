"""End-to-end tests of get_response(): safety routing, disclaimers, and model regressions."""

import json

import numpy as np
import pandas as pd
import pytest

import chatbot
from symptom_model import TRAINING_CSV, build_symptom_vector, rank_diseases
from data_layer import COMMON_NAMES, canonical_disease_name
from safety import CRISIS_MESSAGE, DISCLAIMER, EMERGENCY_MESSAGE
from conftest import ExplodingModel

# None of these appear in intents.json.
ROUTER_PARAPHRASES = [
    ("hey, good morning", "greeting"),
    ("see ya tomorrow", "goodbye"),
    ("are you a robot?", "chatbot"),
    ("who am I talking to, what's your name", "name"),
    ("I don't feel so good", "sick"),
    ("I think I should see a physician", "doctor"),
    ("can you explain what dengue fever is", "disease_info"),
    ("could you describe hepatitis B", "disease_info"),
    ("how is malaria treated", "symptom_info"),
    ("what precautions should I take for typhoid", "symptom_info"),
]
ROUTER_OFF_TOPIC = [
    "blorp",
    "what's the capital of France",
    "the stock market fell on Tuesday",
    "how do I change a car tire",
    "play some jazz music",
]


# --- Safety routing (stub models: fast and deterministic) ---------------------

@pytest.mark.parametrize("text, message", [
    ("I have chest pain", EMERGENCY_MESSAGE),
    ("I can't breathe", EMERGENCY_MESSAGE),
    ("I want to kill myself", CRISIS_MESSAGE),
    # Missed by the phrase rules, caught through symptom extraction.
    ("I have chest pian", EMERGENCY_MESSAGE),
    ("my chest hurts", EMERGENCY_MESSAGE),
    ("I feel breathless", EMERGENCY_MESSAGE),
])
def test_red_flag_bypasses_all_models(make_context, text, message):
    ctx = make_context(router=ExplodingModel(), symptom_model=ExplodingModel())
    history = []
    assert chatbot.get_response(text, ctx, history) == message


def test_red_flag_is_not_logged_or_remembered(make_context, isolated_log):
    ctx = make_context(router=ExplodingModel())
    history = []
    chatbot.get_response("I have chest pain", ctx, history)
    assert history == []
    assert not isolated_log.exists()


def test_symptom_check_includes_prediction_and_disclaimer(make_context):
    ctx = make_context(tag="symptom_check")
    response = chatbot.get_response("I have itching and skin rash", ctx, [])
    assert "itching" in response and "skin rash" in response
    assert canonical_disease_name(ctx.prognosis_labels[0]) in response
    assert response.endswith(DISCLAIMER)


def test_ambiguous_symptoms_list_several_conditions(make_context):
    ctx = make_context(tag="symptom_check", disease_probs={0: 0.3, 1: 0.25, 2: 0.2, 3: 0.1})
    response = chatbot.get_response("I have a headache", ctx, [])
    assert "closest match is" not in response
    for label in ctx.prognosis_labels[:3]:
        assert canonical_disease_name(label) in response
    assert canonical_disease_name(ctx.prognosis_labels[3]) not in response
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


def test_low_similarity_is_rejected_and_logged(make_context, isolated_log):
    ctx = make_context(tag="greeting", similarity=0.1)
    history = []
    assert chatbot.get_response("blorp", ctx, history) == chatbot.NOT_UNDERSTOOD_MESSAGE
    assert history == []
    entry = json.loads(isolated_log.read_text())
    assert entry["reason"] == "no intent" and entry["text"] == "_"


def test_successful_reply_is_added_to_history(make_context):
    ctx = make_context(tag="greeting")
    history = []
    response = chatbot.get_response("Hi", ctx, history)
    assert history == [{"user": "Hi", "bot": response}]


@pytest.mark.parametrize("tag, similarity", [("sick", 0.9), ("greeting", 0.1)])
def test_named_symptom_is_checked_whatever_the_router_says(make_context, tag, similarity):
    ctx = make_context(tag=tag, similarity=similarity)
    response = chatbot.get_response("my head is killing me", ctx, [])
    assert "headache" in response
    assert response.endswith(DISCLAIMER)


# --- Regression checks against the trained models on disk ---------------------

@pytest.mark.slow
def test_symptom_model_matches_dataset(symptom_model, symptom_training):
    _, _, symptom_cols, prognosis_labels = symptom_training
    assert symptom_model.input_shape[-1] == len(symptom_cols)
    assert symptom_model.output_shape[-1] == len(prognosis_labels)


@pytest.mark.slow
def test_symptom_model_accuracy_on_testing_csv(symptom_model, symptom_training):
    """Sanity check only: every Testing.csv row is also in Training.csv.

    For real held-out numbers run src/evaluate_symptom_model.py.
    """
    _, _, symptom_cols, prognosis_labels = symptom_training
    test_df = pd.read_csv(TRAINING_CSV.replace("Training.csv", "Testing.csv"))
    X = test_df[symptom_cols].values.astype(np.float32)
    preds = symptom_model.predict(X, verbose=0).argmax(axis=1)
    predicted = [prognosis_labels[i] for i in preds]
    accuracy = np.mean([p == t for p, t in zip(predicted, test_df["prognosis"])])
    assert accuracy >= 0.95, f"symptom model accuracy dropped to {accuracy:.2%}"


@pytest.mark.slow
def test_symptom_model_is_not_overconfident(symptom_model, symptom_training):
    """Regression: headache and vomiting fit six diseases but gave one at 99%."""
    _, _, symptom_cols, prognosis_labels = symptom_training
    vec = build_symptom_vector(["headache", "vomiting"], symptom_cols)
    ranked = rank_diseases(symptom_model, vec, prognosis_labels)
    assert ranked[0][1] < chatbot.CLEAR_MATCH_CONFIDENCE


# --- Embedding router (real model) --------------------------------------------

@pytest.mark.slow
def test_router_routes_every_training_pattern(router, intents_data):
    for intent in intents_data["intents"]:
        for pattern in intent["patterns"]:
            tag, similarity = router.predict(pattern)
            assert tag == intent["tag"], pattern
            assert similarity > 0.99


@pytest.mark.slow
@pytest.mark.parametrize("text, tag", ROUTER_PARAPHRASES)
def test_router_understands_paraphrases(router, text, tag):
    predicted, similarity = router.predict(text)
    assert predicted == tag
    assert similarity > chatbot.INTENT_SIMILARITY_THRESHOLD


@pytest.mark.slow
@pytest.mark.parametrize("template, tag", [
    ("Treatment for {}", "symptom_info"),
    ("How do I treat {}", "symptom_info"),
    ("what helps with {}", "symptom_info"),
    ("Tell me about {}", "disease_info"),
    ("What is {}?", "disease_info"),
    ("give me some information on {}", "disease_info"),
])
def test_disease_name_does_not_change_the_intent(router, lookup_data, template, tag):
    """Regression: the name used to outweigh the question being asked."""
    for name in [row[0] for row in lookup_data[0]] + list(COMMON_NAMES):
        predicted, similarity = router.predict(template.format(name))
        assert predicted == tag, name
        assert similarity > chatbot.INTENT_SIMILARITY_THRESHOLD, name


@pytest.mark.slow
@pytest.mark.parametrize("text", ROUTER_OFF_TOPIC)
def test_router_rejects_off_topic(router, text):
    _, similarity = router.predict(text)
    assert similarity <= chatbot.INTENT_SIMILARITY_THRESHOLD


@pytest.mark.slow
def test_earlier_turns_do_not_change_routing(make_context, router):
    """Regression: history used to be prepended and override the current message."""
    ctx = make_context(router=router)
    history = []
    chatbot.get_response("I have itching and skin rash", ctx, history)
    response = chatbot.get_response("What is Malaria?", ctx, history)
    assert "mosquito" in response.lower()
    assert len(history) == 2
