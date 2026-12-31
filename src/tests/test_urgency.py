"""Tests for the advice on when to see a doctor."""

import pytest

import chatbot
from data_layer import SEVERITY_CORRECTIONS, load_severity
from safety import (SEE_DOCTOR_IF_LASTING, SEE_DOCTOR_SOON, SEE_DOCTOR_TODAY, urgency_advice)


@pytest.fixture(scope="module")
def severity():
    return load_severity()


@pytest.mark.parametrize("symptoms, advice", [
    (["itching"], SEE_DOCTOR_IF_LASTING),
    (["itching", "vomiting"], SEE_DOCTOR_SOON),
    (["itching", "vomiting", "high_fever"], SEE_DOCTOR_TODAY),
    (["altered_sensorium"], SEE_DOCTOR_TODAY),
    (["yellowing_of_eyes"], SEE_DOCTOR_TODAY),
    # Not in the severity file under this spelling: never the lowest advice.
    (["foul_smell_of urine"], SEE_DOCTOR_SOON),
    ([], SEE_DOCTOR_SOON),
])
def test_most_severe_symptom_decides(severity, symptoms, advice):
    assert urgency_advice(symptoms, severity) == advice


def test_corrections_are_real_symptoms_and_only_raise(severity, monkeypatch):
    monkeypatch.setattr("data_layer.SEVERITY_CORRECTIONS", {})
    original = load_severity()
    for name, level in SEVERITY_CORRECTIONS.items():
        assert original[name] < level == severity[name]


def test_local_answer_has_the_advice(make_context):
    response = chatbot.get_response("I have a high fever and itching",
                                    make_context(tag="symptom_check"), [])
    assert SEE_DOCTOR_TODAY in response
