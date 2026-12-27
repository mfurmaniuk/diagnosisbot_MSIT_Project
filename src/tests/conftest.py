import os

import numpy as np
import pytest

import chatbot


class StubModel:
    """Stands in for a Keras model: predict() always returns the same probabilities."""

    def __init__(self, probs):
        self.probs = np.array([probs], dtype=np.float32)
        self.calls = 0

    def predict(self, x, verbose=0):
        self.calls += 1
        return self.probs


class ExplodingModel:
    """A model that fails the test if it is ever called."""

    def predict(self, x, verbose=0):
        raise AssertionError("model.predict() should not have been called")


@pytest.fixture(autouse=True)
def isolated_exceptions_log(tmp_path, monkeypatch):
    """Keep tests from writing to the real src/db/exceptions.txt."""
    path = tmp_path / "exceptions.txt"
    monkeypatch.setattr(chatbot, "EXCEPTIONS_PATH", str(path))
    return path


@pytest.fixture(scope="session")
def intents_data():
    data, _, _ = chatbot.load_data()
    return data


@pytest.fixture(scope="session")
def lookup_data():
    _, disease_data, symptom_data = chatbot.load_data()
    return disease_data, symptom_data


@pytest.fixture(scope="session")
def vocab(intents_data):
    words, labels, docs_x, docs_y = chatbot.preprocess_data(intents_data)
    return words, labels, docs_x, docs_y


@pytest.fixture(scope="session")
def symptom_training():
    return chatbot.load_symptom_training_data()


@pytest.fixture(scope="session")
def symptom_model():
    if not os.path.exists(chatbot.SYMPTOM_MODEL_PATH):
        pytest.skip("symptom_model.h5 not found; run the chatbot once to train it")
    return chatbot.keras.models.load_model(chatbot.SYMPTOM_MODEL_PATH)


@pytest.fixture(scope="session")
def intent_model():
    if not os.path.exists(chatbot.MODEL_PATH):
        pytest.skip("model.h5 not found; run the chatbot once to train it")
    return chatbot.keras.models.load_model(chatbot.MODEL_PATH)


@pytest.fixture
def make_context(intents_data, lookup_data, vocab, symptom_training):
    """Build a BotContext whose intent model always predicts `tag` with `confidence`."""
    words, labels, _, _ = vocab
    disease_data, symptom_data = lookup_data
    _, _, symptom_cols, prognosis_labels = symptom_training

    def _make(tag=None, confidence=0.99, model=None, symptom_model=None):
        if model is None:
            probs = np.zeros(len(labels))
            probs[labels.index(tag)] = confidence
            model = StubModel(probs)
        if symptom_model is None:
            sym_probs = np.zeros(len(prognosis_labels))
            sym_probs[0] = 0.8
            symptom_model = StubModel(sym_probs)
        return chatbot.BotContext(model, words, labels, intents_data, disease_data,
                                  symptom_data, symptom_model, symptom_cols, prognosis_labels)

    return _make
