import os

import numpy as np
import pytest

# Tests must not depend on a local MySQL server. Set before chatbot is imported.
os.environ["TRIAGEBOT_DATA_SOURCE"] = "csv"
# Nor may they send anything to the Claude API, whatever src/.env says.
os.environ["TRIAGEBOT_ASSISTANT"] = "off"
# Empty values also stop src/.env from setting these.
for _name in ("HOST", "PORT", "NAMES", "LOG"):
    os.environ[f"TRIAGEBOT_WEB_{_name}"] = ""
os.environ["TRIAGEBOT_CLAUDE_DAILY_LIMIT"] = ""

import chatbot
import misunderstood_log
import symptom_model as symptom_model_module
from data_layer import load_severity
from intent_router import load_encoder
from symptoms import load_synonyms


class StubModel:
    """Stands in for a Keras model: predict() always returns the same probabilities."""

    def __init__(self, probs):
        self.probs = np.array([probs], dtype=np.float32)
        self.calls = 0

    def predict(self, x, verbose=0):
        self.calls += 1
        return self.probs


class StubRouter:
    """Stands in for IntentRouter: always predicts the same tag and similarity."""

    def __init__(self, tag, similarity):
        self.result = (tag, similarity)

    def predict(self, text):
        return self.result


class ExplodingModel:
    """A model or router that fails the test if it is ever called."""

    def predict(self, *args, **kwargs):
        raise AssertionError("predict() should not have been called")


@pytest.fixture(autouse=True)
def isolated_log(tmp_path, monkeypatch):
    """Keep tests from writing to the real src/db/misunderstood.jsonl."""
    path = tmp_path / "misunderstood.jsonl"
    monkeypatch.setattr(misunderstood_log, "LOG_PATH", str(path))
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
def symptom_training():
    return chatbot.load_symptom_training_data()


@pytest.fixture(scope="session")
def symptom_model():
    path = symptom_model_module.SYMPTOM_MODEL_PATH
    if not os.path.exists(path):
        pytest.skip("symptom_model.h5 not found; run the chatbot once to train it")
    return symptom_model_module.keras.models.load_model(path, compile=False)


@pytest.fixture(scope="session")
def router(intents_data, lookup_data):
    """The real embedding router (downloads the model on first use)."""
    return chatbot.build_router(intents_data, lookup_data[0], load_encoder())


@pytest.fixture
def make_context(intents_data, lookup_data, symptom_training):
    """Build a BotContext whose router always predicts `tag` with `similarity`."""
    disease_data, symptom_data = lookup_data
    _, _, symptom_cols, prognosis_labels = symptom_training

    def _make(tag=None, similarity=0.99, router=None, symptom_model=None, disease_probs=None):
        if symptom_model is None:
            sym_probs = np.zeros(len(prognosis_labels))
            for index, prob in (disease_probs or {0: 0.9}).items():
                sym_probs[index] = prob
            symptom_model = StubModel(sym_probs)
        return chatbot.BotContext(router or StubRouter(tag, similarity), intents_data,
                                  disease_data, symptom_data, symptom_model, symptom_cols,
                                  prognosis_labels, load_synonyms(), load_severity())

    return _make
