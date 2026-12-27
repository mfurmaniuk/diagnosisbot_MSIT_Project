"""Tests for data loading, preprocessing, and the pure helper functions in chatbot.py."""

import numpy as np
import pandas as pd
import pytest

import chatbot


# --- Data loading -------------------------------------------------------------

def test_intents_have_required_fields(intents_data):
    for intent in intents_data["intents"]:
        assert intent["tag"]
        assert intent["patterns"], f"{intent['tag']} has no patterns"
        assert intent["responses"], f"{intent['tag']} has no responses"


def test_intent_tags_are_unique(intents_data):
    tags = [i["tag"] for i in intents_data["intents"]]
    assert len(tags) == len(set(tags))


def test_pipeline_tags_exist_in_intents(intents_data):
    tags = {i["tag"] for i in intents_data["intents"]}
    assert {"symptom_check", "disease_info", "symptom_info"} <= tags


def test_symptom_training_data_shapes(symptom_training):
    X, y, symptom_cols, prognosis_labels = symptom_training
    assert X.shape == (4920, 132)
    assert y.shape == (4920, 41)
    assert len(symptom_cols) == 132
    assert len(prognosis_labels) == 41
    assert "prognosis" not in symptom_cols


def test_symptom_features_are_binary(symptom_training):
    X, y, _, _ = symptom_training
    assert set(np.unique(X)) <= {0.0, 1.0}
    assert np.all(y.sum(axis=1) == 1), "each row should be one-hot encoded"


def test_testing_csv_matches_training_columns(symptom_training):
    _, _, symptom_cols, prognosis_labels = symptom_training
    test_df = pd.read_csv(chatbot.TRAINING_CSV.replace("Training.csv", "Testing.csv"))
    assert [c for c in test_df.columns if c != "prognosis"] == symptom_cols
    assert set(test_df["prognosis"]) <= set(prognosis_labels)


def test_lookup_data_loaded(lookup_data):
    disease_data, symptom_data = lookup_data
    assert len(disease_data) == 41
    assert len(symptom_data) == 41
    assert all(len(row) == 2 for row in disease_data)
    assert all(len(row) == 5 for row in symptom_data)


def test_every_predictable_disease_has_precautions(symptom_training, lookup_data):
    _, _, _, prognosis_labels = symptom_training
    _, symptom_data = lookup_data
    precaution_names = {row[0].strip() for row in symptom_data}
    assert {p.strip() for p in prognosis_labels} <= precaution_names


@pytest.mark.xfail(strict=True, reason=(
    "Data mismatch: Training.csv spells 'Dimorphic hemmorhoids(piles)' but "
    "symptom_Description.csv has 'Dimorphic hemorrhoids(piles)'. "
    "Remove this marker once the names are reconciled."))
def test_every_predictable_disease_has_description(symptom_training, lookup_data):
    _, _, _, prognosis_labels = symptom_training
    disease_data, _ = lookup_data
    description_names = {row[0].strip() for row in disease_data}
    assert {p.strip() for p in prognosis_labels} <= description_names


# --- Intent preprocessing -----------------------------------------------------

def test_preprocess_data_vocab_is_sorted_and_unique(vocab):
    words, labels, docs_x, docs_y = vocab
    assert words == sorted(set(words))
    assert labels == sorted(set(labels))
    assert len(docs_x) == len(docs_y)


def test_training_data_shapes(vocab):
    words, labels, docs_x, docs_y = vocab
    training, output = chatbot.create_training_data(words, labels, docs_x, docs_y)
    assert training.shape == (len(docs_x), len(words))
    assert output.shape == (len(docs_x), len(labels))
    assert np.all(output.sum(axis=1) == 1)


def test_bag_of_words_marks_known_words(vocab):
    words, *_ = vocab
    bag = chatbot.bag_of_words("Hello there", words)
    assert bag.shape == (1, len(words))
    assert bag[0, words.index(chatbot.stemmer.stem("hello"))] == 1


def test_bag_of_words_ignores_unknown_words(vocab):
    words, *_ = vocab
    assert chatbot.bag_of_words("zzzqqq xyzzy", words).sum() == 0


# --- Symptom extraction -------------------------------------------------------

@pytest.fixture
def symptom_cols(symptom_training):
    return symptom_training[2]


def test_extract_symptoms_finds_listed_symptoms(symptom_cols):
    found = chatbot.extract_symptoms("I have itching, skin rash, and high fever", symptom_cols)
    assert set(found) == {"itching", "skin_rash", "high_fever"}


def test_extract_symptoms_prefers_longest_phrase(symptom_cols):
    # "high fever" must not also produce a separate partial match.
    found = chatbot.extract_symptoms("high fever", symptom_cols)
    assert found == ["high_fever"]


def test_extract_symptoms_is_case_insensitive(symptom_cols):
    assert "headache" in chatbot.extract_symptoms("HEADACHE", symptom_cols)


def test_extract_symptoms_returns_empty_for_no_match(symptom_cols):
    assert chatbot.extract_symptoms("I feel great today", symptom_cols) == []


def test_extract_symptoms_known_limitation_paraphrase(symptom_cols):
    # Documents the current exact-substring limitation (Phase 1 will improve this).
    assert "headache" not in chatbot.extract_symptoms("my head is killing me", symptom_cols)


def test_build_symptom_vector(symptom_cols):
    vec = chatbot.build_symptom_vector(["itching", "headache", "not_a_symptom"], symptom_cols)
    assert vec.shape == (1, len(symptom_cols))
    assert vec.sum() == 2
    assert vec[0, symptom_cols.index("itching")] == 1
    assert vec[0, symptom_cols.index("headache")] == 1


# --- Entity extraction and lookups -------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("What is Malaria?", "Malaria"),
    ("Tell me about Allergy", "Allergy"),
    ("What are the precautions for Drug Reaction", "Drug Reaction"),
    ("Treatment for Jaundice", "Jaundice"),
    ("Malaria", "Malaria"),
])
def test_extract_entity_from_input(text, expected):
    assert chatbot.extract_entity_from_input(text) == expected


def test_check_disease_info_found(lookup_data):
    disease_data, _ = lookup_data
    assert "mosquito" in chatbot.check_disease_info(disease_data, "Malaria").lower()


def test_check_disease_info_not_found(lookup_data):
    disease_data, _ = lookup_data
    assert chatbot.check_disease_info(disease_data, "Not A Disease") == "Disease information not found."


def test_check_symptom_info_found(lookup_data):
    _, symptom_data = lookup_data
    result = chatbot.check_symptom_info(symptom_data, "Drug Reaction")
    assert result.startswith("Immediate: stop irritation")


def test_check_symptom_info_not_found(lookup_data):
    _, symptom_data = lookup_data
    assert chatbot.check_symptom_info(symptom_data, "Not A Disease") == "Symptom information not found."


# --- Conversation history -----------------------------------------------------

def test_update_history_caps_at_ten():
    history = []
    for i in range(15):
        chatbot.update_history(history, f"u{i}", f"b{i}")
    assert len(history) == 10
    assert history[0]["user"] == "u5"
    assert history[-1]["user"] == "u14"


def test_contextual_input_includes_history():
    history = [{"user": "hi", "bot": "hello"}]
    assert chatbot.get_contextual_input(history, "I have a fever") == \
        "User: hi Bot: hello User: I have a fever"
