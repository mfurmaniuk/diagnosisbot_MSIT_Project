"""Tests for symptom extraction: exact phrases, synonyms, and typos."""

import pytest

from symptoms import extract_symptoms, load_synonyms, tokenize


@pytest.fixture
def symptom_cols(symptom_training):
    return symptom_training[2]


@pytest.mark.parametrize("text, expected", [
    # Column names as written
    ("I have itching, skin rash, and high fever", {"itching", "skin_rash", "high_fever"}),
    ("HEADACHE", {"headache"}),
    ("foul smell of urine", {"foul_smell_of urine"}),
    # Synonyms and paraphrases
    ("my head is killing me", {"headache"}),
    ("I've been throwing up and I'm exhausted", {"vomiting", "fatigue"}),
    ("my stomach hurts and I feel nauseous", {"stomach_pain", "nausea"}),
    ("I can\u2019t concentrate", {"lack_of_concentration"}),
    # Longest phrase wins and uses up its words
    ("I have a mild fever", {"mild_fever"}),
    ("I have a fever", {"high_fever"}),
    # Typos
    ("bad hedache and vomitting", {"headache", "vomiting"}),
    ("I have joint pian", {"joint_pain"}),
    ("constipaton", {"constipation"}),
    # Not symptoms
    ("I feel great today", set()),
    ("what are you smelling", set()),
    ("I love scomatic cooking", set()),
    ("", set()),
])
def test_extract_symptoms(symptom_cols, text, expected):
    assert set(extract_symptoms(text, symptom_cols)) == expected


def test_repeated_symptom_is_reported_once(symptom_cols):
    assert extract_symptoms("headache, my head hurts, hedache", symptom_cols) == ["headache"]


def test_every_column_name_is_extracted(symptom_cols):
    for col in symptom_cols:
        if col.endswith(".1"):  # pandas' name for the duplicate fluid_overload column
            continue
        assert extract_symptoms(col.replace("_", " "), symptom_cols) == [col]


def test_synonyms_are_valid(symptom_cols):
    """Every key is a real column and no phrase is claimed by two symptoms."""
    synonyms = load_synonyms()
    assert set(synonyms) <= set(symptom_cols)
    owners = {}
    for col, phrases in synonyms.items():
        for phrase in phrases:
            assert tokenize(phrase), f"empty phrase under {col}"
            assert owners.setdefault(tuple(tokenize(phrase)), col) == col, phrase


def test_every_synonym_is_extracted(symptom_cols):
    for col, phrases in load_synonyms().items():
        for phrase in phrases:
            assert extract_symptoms(phrase, symptom_cols) == [col], phrase
