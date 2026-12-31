"""Symptom -> disease model: data, training, and prediction.

Training.csv holds 4920 rows but only 304 distinct ones, each close to a
disease's complete symptom list. People type two or three symptoms, so the model
is trained on random partial lists drawn from those distinct rows. That teaches
it to spread its confidence when the symptoms fit several diseases.
"""

import os

import numpy as np
import pandas as pd
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_CSV = os.path.join(BASE_DIR, "db", "source_data", "chatbot-symptom-checker", "Training.csv")
SYMPTOM_MODEL_PATH = os.path.join(BASE_DIR, "symptom_model.h5")

# Below this the bot lists several conditions instead of naming one. The model's
# confidence is close to its accuracy on held-out data (docs/evaluation/), so a
# named disease should be right at least about 8 times in 10 on that data.
CLEAR_MATCH_CONFIDENCE = 0.8

SAMPLES_PER_DISEASE = 200
# How many symptoms a training sample keeps; None keeps the whole row. The same
# choices apply to every disease, so that a short list is not in itself evidence
# for a disease with few symptoms.
PARTIAL_SIZES = (1, 2, 3, 4, 5, 6, None)
MAX_EPOCHS = 60
# Used when training on every row, with nothing held out to stop early on.
# Typical early-stopping point reported by evaluate_symptom_model.py.
FINAL_EPOCHS = 25


def load_symptom_training_data():
    """Return (X, y, symptom columns, disease labels) with duplicate rows removed.

    y holds label indices. Dropping duplicates before any split is essential:
    otherwise copies of the same row land in both training and test data.
    """
    df = pd.read_csv(TRAINING_CSV).drop_duplicates()
    symptom_cols = [c for c in df.columns if c != "prognosis"]
    labels = sorted(df["prognosis"].unique().tolist())
    X = df[symptom_cols].values.astype(np.float32)
    y = df["prognosis"].map({label: i for i, label in enumerate(labels)}).values
    return X, y, symptom_cols, labels


def keep_random_symptoms(row, count, rng):
    """Return a copy of a symptom vector with only `count` of its symptoms kept."""
    present = np.flatnonzero(row)
    partial = np.zeros_like(row)
    partial[rng.choice(present, size=min(count, len(present)), replace=False)] = 1
    return partial


def make_partial_samples(X, y, per_disease, rng):
    """Draw random partial symptom lists, equally many for every disease."""
    samples, targets = [], []
    for disease in np.unique(y):
        rows = X[y == disease]
        for _ in range(per_disease):
            row = rows[rng.integers(len(rows))]
            count = PARTIAL_SIZES[rng.integers(len(PARTIAL_SIZES))] or len(row)
            samples.append(keep_random_symptoms(row, count, rng))
            targets.append(disease)
    return np.array(samples), np.array(targets)


def create_symptom_model(input_size, output_size):
    """Build a classifier: binary symptom vector -> disease probabilities."""
    model = keras.Sequential([
        keras.layers.InputLayer(shape=(input_size,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(output_size, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def fit_symptom_model(X, y, output_size, epochs, validation=None, seed=0):
    """Train on the given samples; with validation data, stop early on its loss."""
    keras.utils.set_random_seed(seed)
    model = create_symptom_model(X.shape[1], output_size)
    callbacks = []
    if validation is not None:
        callbacks.append(keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True))
    history = model.fit(X, y, epochs=epochs, batch_size=64, verbose=0,
                        validation_data=validation, callbacks=callbacks)
    return model, history


def load_or_train_symptom_model(X, y, output_size):
    """Load symptom_model.h5 if it exists, otherwise train on all rows and save it."""
    if os.path.exists(SYMPTOM_MODEL_PATH):
        return keras.models.load_model(SYMPTOM_MODEL_PATH, compile=False)
    print("Training the symptom model...")
    X_partial, y_partial = make_partial_samples(X, y, SAMPLES_PER_DISEASE, np.random.default_rng(0))
    model, _ = fit_symptom_model(X_partial, y_partial, output_size, FINAL_EPOCHS)
    model.save(SYMPTOM_MODEL_PATH)
    return model


def build_symptom_vector(symptoms_found, symptom_cols):
    """Convert matched symptom column names into a binary feature vector."""
    vec = np.zeros((1, len(symptom_cols)), dtype=np.float32)
    for sym in symptoms_found:
        if sym in symptom_cols:
            vec[0, symptom_cols.index(sym)] = 1
    return vec


def rank_diseases(model, symptom_vector, labels, top=3):
    """Return the `top` most likely (disease, confidence) pairs, best first."""
    probs = model.predict(symptom_vector, verbose=0)[0]
    return [(labels[i], float(probs[i])) for i in np.argsort(-probs)[:top]]
