"""Evaluate symptom -> disease models on held-out data.

    .venv/Scripts/python.exe src/evaluate_symptom_model.py

Splits the distinct rows of Training.csv 60/20/20 (train/validation/test),
repeats that for several seeds, and writes docs/evaluation/. Every model is
scored on full symptom lists and on partial ones, which is how people really
describe symptoms.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor

SPLIT_SEEDS = (0, 1, 2)
# One process per split. Share the cores between them; this must be set before
# the numeric libraries are imported.
_THREADS = str(max(1, (os.cpu_count() or 1) // len(SPLIT_SEEDS)))
for _name in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
    os.environ.setdefault(_name, _THREADS)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", _THREADS)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB

from symptom_model import (BASE_DIR, MAX_EPOCHS, SAMPLES_PER_DISEASE, fit_symptom_model,
                           keep_random_symptoms, load_symptom_training_data,
                           make_partial_samples)

OUTPUT_DIR = os.path.join(os.path.dirname(BASE_DIR), "docs", "evaluation")
SYMPTOM_COUNTS = (1, 2, 3, 4, None)  # None: every symptom in the row
DRAWS_PER_ROW = 10

OLD = "Neural net, old training (repeated full lists)"
OLD_COPIES = 16  # Training.csv repeats each distinct row about 16 times
OLD_EPOCHS = 100
NET = "Neural net, partial lists"
TREES = "Gradient-boosted trees, partial lists"
BAYES = "Naive Bayes, partial lists"


def split(X, y, seed):
    """Stratified 60/20/20 split of the distinct rows."""
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def expected_calibration_error(confidence, correct, bins=10):
    """Average gap between stated confidence and actual accuracy."""
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return sum(np.mean(index == b) * abs(confidence[index == b].mean() - correct[index == b].mean())
               for b in np.unique(index))


def score(probs, y):
    """Metrics for one set of predictions."""
    predicted = probs.argmax(axis=1)
    confidence, correct = probs.max(axis=1), predicted == y
    top3 = np.argsort(-probs, axis=1)[:, :3]
    return {
        "accuracy": correct.mean(),
        "top-3 accuracy": np.mean([t in row for t, row in zip(y, top3)]),
        "macro F1": f1_score(y, predicted, average="macro", labels=np.unique(y), zero_division=0),
        "mean confidence": confidence.mean(),
        "calibration error": expected_calibration_error(confidence, correct),
        "wrong at 90%+": np.mean(~correct & (confidence >= 0.9)),
    }


def test_sets(X, y, rng):
    """Yield (symptom count, X, y), with several random draws per row when partial."""
    for count in SYMPTOM_COUNTS:
        if count is None:
            yield "all", X, y
        else:
            yield str(count), np.array([keep_random_symptoms(row, count, rng)
                                        for row in X for _ in range(DRAWS_PER_ROW)]), \
                np.repeat(y, DRAWS_PER_ROW)


def train_all(train, val, n_labels, seed):
    """Fit every model; returns ({name: predict function}, epochs used by NET)."""
    rng = np.random.default_rng(seed)
    X_part, y_part = make_partial_samples(*train, SAMPLES_PER_DISEASE, rng)
    val_part = make_partial_samples(*val, 50, rng)
    old, _ = fit_symptom_model(np.repeat(train[0], OLD_COPIES, axis=0),
                               np.repeat(train[1], OLD_COPIES), n_labels, OLD_EPOCHS, seed=seed)
    net, history = fit_symptom_model(X_part, y_part, n_labels, MAX_EPOCHS, val_part, seed)
    trees = HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=15, learning_rate=0.1,
                                           random_state=seed).fit(X_part, y_part)
    bayes = BernoulliNB(alpha=0.1).fit(X_part, y_part)
    return {
        OLD: lambda X: old.predict(X, verbose=0),
        NET: lambda X: net.predict(X, verbose=0),
        TREES: trees.predict_proba,
        BAYES: bayes.predict_proba,
    }, int(np.argmin(history.history["val_loss"])) + 1


def evaluate_split(seed):
    """Train and score every model on one split."""
    start = time.time()
    X, y, _, labels = load_symptom_training_data()
    rows, truth, predicted = [], [], []
    train, val, test = split(X, y, seed)
    models, best_epoch = train_all(train, val, len(labels), seed)
    for part, data in (("validation", val), ("test", test)):
        for count, X_eval, y_eval in test_sets(*data, np.random.default_rng(100 + seed)):
            for name, predict in models.items():
                probs = predict(X_eval)
                rows.append({"split": part, "seed": seed, "model": name,
                             "symptoms given": count, **score(probs, y_eval)})
                if part == "test" and name == NET and count == "3":
                    truth.extend(y_eval)
                    predicted.extend(probs.argmax(axis=1))
    print(f"split {seed}: {time.time() - start:.0f}s, best epoch {best_epoch}", flush=True)
    return rows, truth, predicted, best_epoch


def main():
    _, _, _, labels = load_symptom_training_data()
    with ProcessPoolExecutor(len(SPLIT_SEEDS)) as pool:
        results = list(pool.map(evaluate_split, SPLIT_SEEDS))
    rows, truth, predicted = (sum((r[i] for r in results), []) for i in range(3))
    epochs = [r[3] for r in results]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.round(4).to_csv(os.path.join(OUTPUT_DIR, "scores.csv"), index=False)
    matrix = confusion_matrix(truth, predicted, labels=range(len(labels)))
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        os.path.join(OUTPUT_DIR, "confusion_matrix.csv"))
    per_class = pd.DataFrame({
        "disease": labels,
        "f1": f1_score(truth, predicted, average=None, labels=range(len(labels)), zero_division=0),
        "test samples": matrix.sum(axis=1),
    }).sort_values("f1")
    per_class.round(3).to_csv(os.path.join(OUTPUT_DIR, "per_class_f1.csv"), index=False)

    pd.set_option("display.width", 200)
    metrics = list(scores.columns[4:])
    for part in ("validation", "test"):
        print(f"\n{part.upper()} (mean over {len(SPLIT_SEEDS)} splits)")
        print(scores[scores.split == part].groupby(["symptoms given", "model"])[metrics]
              .mean().round(3).to_string())
    print("\nLargest spread between splits:",
          scores[scores.split == "test"].groupby(["symptoms given", "model"])["accuracy"]
          .agg(lambda s: s.max() - s.min()).max().round(3))
    print("\nWeakest diseases (3 symptoms given):\n", per_class.head(8).to_string(index=False))
    print("\nBest epochs:", epochs)


if __name__ == "__main__":
    main()
