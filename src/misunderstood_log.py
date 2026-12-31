"""A log of messages the bot did not understand, without personal details.

Each line of db/misunderstood.jsonl is one JSON object. The text keeps only
words that are on a fixed list, built from the bot's own data and common English
words. Everything else becomes "_" and anything with a digit becomes "#", so
names, places, ages and phone numbers do not get in. A name that is also a
listed word ("Will") can. There is a date but no time, and nothing about who wrote it.
"""

import json
import os
import threading
from datetime import date

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from symptoms import tokenize

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "db", "misunderstood.jsonl")
MAX_LOG_BYTES = 1_000_000  # logging stops here, so that nobody can fill the disk
MAX_WORDS = 40

# Words people use about how they feel that the bot's own data may not have.
# Do not add names, places, jobs or relatives.
_EVERYDAY_WORDS = frozenset("""
    im ive id dont doesnt didnt cant wont isnt havent hasnt whats its thats
    ache aches aching achy awful bad better burning burns cold dizzy dry faint feel feeling feels
    felt funny heavy hot hurt hurting hurts ill itchy numb odd pounding queasy shaky sick sharp
    sleepy sore spinning stiff strange swollen tender throbbing tight tingling tired uncomfortable
    unwell weak weird wobbly woozy worse worst
    ankle arm arms back belly body bone bones chest ear ears elbow eye eyes face finger fingers
    foot feet hand hands head heart hip jaw knee knees leg legs lip lips lung lungs mouth neck
    nose shoulder shoulders side skin stomach throat toe toes tongue tooth teeth tummy wrist
    ago day days hour hours month months morning night since sleep today tonight week weeks year
    years yesterday
    doctor drink drinking eat eating food have having help hospital medicine pain painful please
    going pressure problem problems pill pills symptom symptoms think treat treatment walk walking
""".split())

_lock = threading.Lock()


def known_words(ctx):
    """Return the words that may appear in the log."""
    texts = [pattern for intent in ctx.data["intents"] for pattern in intent["patterns"]]
    texts += ctx.symptom_cols
    texts += [phrase for phrases in ctx.synonyms.values() for phrase in phrases]
    texts += [row[0] for row in ctx.disease_data]
    words = {word for text in texts for word in tokenize(text)}
    return words | ENGLISH_STOP_WORDS | _EVERYDAY_WORDS


def redact(text, allowed):
    """Replace every word that is not allowed."""
    words = tokenize(text)
    kept = ["#" if any(c.isdigit() for c in word) else word if word in allowed else "_"
            for word in words[:MAX_WORDS]]
    return " ".join(kept + ["..."] * (len(words) > MAX_WORDS))


def log_misunderstood(text, reason, tag, similarity, ctx):
    """Add one line to the log. A problem with the file never stops the reply."""
    entry = {
        "date": date.today().isoformat(),
        "reason": reason,
        "closest_intent": tag,
        "similarity": round(similarity, 2),
        "text": redact(text, known_words(ctx)),
    }
    try:
        with _lock, open(LOG_PATH, "a", encoding="utf-8") as f:
            if f.tell() < MAX_LOG_BYTES:
                f.write(json.dumps(entry) + "\n")
    except OSError as e:
        print(f"(Could not write the log of misunderstood messages: {e.strerror})")
