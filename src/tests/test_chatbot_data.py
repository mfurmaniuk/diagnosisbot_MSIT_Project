"""Tests for data loading, preprocessing, and the pure helper functions in chatbot.py."""

import numpy as np
import pandas as pd
import pytest

import chatbot
from symptom_model import TRAINING_CSV, build_symptom_vector
from data_layer import COMMON_NAMES, canonical_disease_name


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
    assert X.shape == (304, 132), "duplicate rows must be dropped"
    assert y.shape == (304,)
    assert len(np.unique(X, axis=0)) == len(X)
    assert len(symptom_cols) == 132
    assert len(prognosis_labels) == 41
    assert "prognosis" not in symptom_cols


def test_symptom_features_are_binary(symptom_training):
    X, y, _, _ = symptom_training
    assert set(np.unique(X)) <= {0.0, 1.0}
    assert set(y) == set(range(41))


def test_testing_csv_matches_training_columns(symptom_training):
    _, _, symptom_cols, prognosis_labels = symptom_training
    test_df = pd.read_csv(TRAINING_CSV.replace("Training.csv", "Testing.csv"))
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
    precaution_names = {row[0] for row in symptom_data}
    assert {canonical_disease_name(p) for p in prognosis_labels} <= precaution_names


def test_every_predictable_disease_has_description(symptom_training, lookup_data):
    _, _, _, prognosis_labels = symptom_training
    disease_data, _ = lookup_data
    description_names = {row[0] for row in disease_data}
    assert {canonical_disease_name(p) for p in prognosis_labels} <= description_names


# --- Symptom vector ----------------------------------------------------------

@pytest.fixture
def symptom_cols(symptom_training):
    return symptom_training[2]


def test_build_symptom_vector(symptom_cols):
    vec = build_symptom_vector(["itching", "headache", "not_a_symptom"], symptom_cols)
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


@pytest.mark.parametrize("text, expected", [
    ("What should I do for Dengue", "Dengue"),
    ("how to manage gerd?", "GERD"),
    ("tell me about hepatitis b please", "Hepatitis B"),
    ("what is hypothyroidism", "Hypothyroidism"),
    ("how do I treat hyperthyroidism", "Hyperthyroidism"),
    ("tell me about piles", "Dimorphic hemorrhoids (piles)"),
    ("what is an overactive thyroid", "Hyperthyroidism"),
    # Near-misses must not resolve to a similar-looking disease.
    ("how do I treat hypotension", None),
    ("what is hyperthyroidsm", None),
])
def test_find_disease_name(lookup_data, text, expected):
    disease_data, _ = lookup_data
    assert chatbot.find_disease_name(text, [row[0] for row in disease_data]) == expected


def test_common_names_point_to_real_diseases(lookup_data):
    names = {row[0].lower() for rows in lookup_data for row in rows}
    assert {name.lower() for name in COMMON_NAMES.values()} <= names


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
