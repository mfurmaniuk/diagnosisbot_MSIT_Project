import pytest

from safety import (CRISIS_MESSAGE, DISCLAIMER, EMERGENCY_MESSAGE, TRIAGE_TAGS,
                    check_red_flags, with_disclaimer)


@pytest.mark.parametrize("text, category", [
    ("I want to kill myself", "self_harm"),
    ("I've been having suicidal thoughts", "self_harm"),
    ("I don't want to live anymore", "self_harm"),
    ("sometimes I think about hurting myself", "self_harm"),
    ("I want to end my life", "self_harm"),
    ("I have chest pain and sweating", "cardiac"),
    ("there's a crushing pain in my chest", "cardiac"),
    ("I think I'm having a heart attack", "cardiac"),
    ("I can't breathe", "breathing"),
    ("I cant breathe properly", "breathing"),
    ("I can\u2019t breathe", "breathing"),  # curly apostrophe from phones
    ("I'm having trouble breathing", "breathing"),
    ("severe shortness of breath", "breathing"),
    ("my face is drooping and I have slurred speech", "stroke"),
    ("sudden numbness in my arm", "stroke"),
    ("I cut my hand and it won't stop bleeding", "bleeding"),
    ("I'm coughing up blood", "bleeding"),
    ("my dad passed out", "consciousness"),
    ("she had a seizure", "consciousness"),
    ("I think I took an overdose", "overdose"),
    ("my throat is closing up after eating peanuts", "anaphylaxis"),
])
def test_red_flags_are_detected(text, category):
    flag = check_red_flags(text)
    assert flag is not None, f"expected a red flag for: {text!r}"
    assert flag.category == category


@pytest.mark.parametrize("text", [
    "CHEST PAIN",
    "  i   can't    breathe  ",
    "Chest Pain!!!",
])
def test_red_flags_ignore_case_and_spacing(text):
    assert check_red_flags(text) is not None


@pytest.mark.parametrize("text", [
    "",
    "Hi there",
    "I have itching and a skin rash",
    "I have a headache and nausea",
    "What is Malaria?",
    "What are the precautions for Allergy",
    "I'm feeling sick",
    "my stomach hurts",
])
def test_ordinary_inputs_are_not_flagged(text):
    assert check_red_flags(text) is None


def test_negation_still_flags_by_design():
    # Plain denials are cut out beforehand by remove_denials(); see test_denials.py.
    assert check_red_flags("I don't have chest pain") is not None


def test_self_harm_takes_priority_over_physical_emergency():
    flag = check_red_flags("I have chest pain and I want to die")
    assert flag.category == "self_harm"
    assert flag.message == CRISIS_MESSAGE


def test_crisis_message_points_to_988():
    assert "988" in CRISIS_MESSAGE


def test_emergency_message_points_to_emergency_services():
    assert "911" in EMERGENCY_MESSAGE


@pytest.mark.parametrize("tag", sorted(TRIAGE_TAGS))
def test_disclaimer_added_to_triage_responses(tag):
    assert with_disclaimer("Some answer.", tag).endswith(DISCLAIMER)


@pytest.mark.parametrize("tag", ["greeting", "goodbye", "name", "chatbot"])
def test_disclaimer_not_added_to_small_talk(tag):
    assert with_disclaimer("Hello!", tag) == "Hello!"


def test_disclaimer_not_duplicated():
    once = with_disclaimer("Answer.", "symptom_check")
    assert with_disclaimer(once, "symptom_check").count(DISCLAIMER) == 1
