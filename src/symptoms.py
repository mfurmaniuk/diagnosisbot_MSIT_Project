"""Symptom extraction: free text -> symptom column names from Training.csv.

Three layers, all plain code: exact phrase matching on word boundaries, a
synonyms table (db/symptom_synonyms.json), and a conservative typo match.
Negation is not handled: "no fever" still counts as fever.
"""

import json
import os
import re
from difflib import SequenceMatcher

SYNONYMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "db", "symptom_synonyms.json")

# Tuned so that one dropped or added letter matches, but one swapped letter in a
# short word does not ("smelling" must not match "swelling").
FUZZY_RATIO = 0.88
FUZZY_MIN_LENGTH = 5


def tokenize(text):
    """Lowercase, drop apostrophes, and split into alphanumeric words."""
    text = text.lower().replace("\u2019", "").replace("'", "")
    return re.findall(r"[a-z0-9]+", text)


def load_synonyms(path=SYNONYMS_PATH):
    """Load {symptom column: [alternative phrases]}."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def words_match(word, target):
    """True if word equals target or is a likely misspelling of it."""
    if word == target:
        return True
    if word[0] != target[0]:
        return False
    if len(word) == len(target) >= 4:
        diffs = [i for i, (a, b) in enumerate(zip(word, target)) if a != b]
        if (len(diffs) == 2 and diffs[1] == diffs[0] + 1
                and word[diffs[0]] == target[diffs[1]]
                and word[diffs[1]] == target[diffs[0]]):
            return True  # adjacent letters swapped: "pian" for "pain"
    if min(len(word), len(target)) < FUZZY_MIN_LENGTH:
        return False
    return SequenceMatcher(None, word, target).ratio() >= FUZZY_RATIO


def _exact(word, target):
    return word == target


def extract_symptoms(user_input, symptom_cols, synonyms=None):
    """Return the symptom columns mentioned in user_input, without duplicates."""
    if synonyms is None:
        synonyms = load_synonyms()
    phrases = [(tokenize(col), col) for col in symptom_cols]
    phrases += [(tokenize(phrase), col)
                for col, alternatives in synonyms.items() if col in symptom_cols
                for phrase in alternatives]
    # Longest phrases first, so "high fever" is not consumed as plain "fever".
    phrases.sort(key=lambda item: (-len(item[0]), -sum(map(len, item[0]))))

    words = tokenize(user_input)
    found = []
    # All exact matches are taken before any typo match gets a chance.
    for matches in (_exact, words_match):
        for phrase, col in phrases:
            size = len(phrase)
            for start in range(len(words) - size + 1):
                window = words[start:start + size]
                if None in window or not all(map(matches, window, phrase)):
                    continue
                # Matched words are used up and cannot count for another symptom.
                words[start:start + size] = [None] * size
                if col not in found:
                    found.append(col)
    return found
