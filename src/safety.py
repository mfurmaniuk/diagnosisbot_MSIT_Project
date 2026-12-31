"""Safety layer for TriageBot.

Pure code, no models: this runs BEFORE any classifier sees the user's input.
If a red-flag phrase is found, the bot replies with an urgent-care message and
the ML pipeline is bypassed entirely.

Design choice: this filter deliberately errs toward false positives. It does
not try to understand negation ("I have no chest pain" still triggers), because
missing a real emergency is far worse than over-warning about a non-emergency.
"""

import re
from dataclasses import dataclass
from typing import Optional

DISCLAIMER = ("Note: TriageBot is not a medical diagnosis. "
              "For a real diagnosis, please see a licensed healthcare professional.")

# Intent tags whose responses are health-related and must carry the disclaimer.
TRIAGE_TAGS = frozenset({"symptom_check", "disease_info", "symptom_info", "sick"})

EMERGENCY_MESSAGE = (
    "Your message mentions a symptom that can be a medical emergency. "
    "Please call 911 (or your local emergency number) or go to the nearest "
    "emergency room now. Don't wait for a chatbot to assess this."
)

CRISIS_MESSAGE = (
    "It sounds like you may be going through something really hard, and you "
    "deserve support right now. In the US you can call or text 988 to reach the "
    "988 Suicide & Crisis Lifeline, any time, day or night. If you are in "
    "immediate danger, please call 911 (or your local emergency number)."
)


@dataclass(frozen=True)
class RedFlag:
    category: str
    message: str


# Order matters: the first matching category wins. Self-harm comes first
# because it needs a different resource than a physical emergency.
_RED_FLAG_RULES = [
    ("self_harm", CRISIS_MESSAGE, [
        r"suicid",
        r"\bkill(ing)? myself\b",
        r"\bend(ing)? (my|it all|my own) li(fe|ves)\b",
        r"\bend it all\b",
        r"\bwant(ed)? to die\b",
        r"\bdon'?t want to (live|be alive)\b",
        r"\bno reason to live\b",
        r"\bself[- ]?harm",
        r"\b(hurt(ing)?|harm(ing)?|cut(ting)?) myself\b",
    ]),
    ("cardiac", EMERGENCY_MESSAGE, [
        r"\bchest pains?\b",
        r"\bpain in (my|the) chest\b",
        r"\bchest (pressure|tightness)\b",
        r"\b(tight|heavy) chest\b",
        r"\bheart attack\b",
    ]),
    ("breathing", EMERGENCY_MESSAGE, [
        r"\bcan'?t breathe?\b",
        r"\bcan ?not breathe?\b",
        r"\bunable to breathe\b",
        r"\b(difficulty|trouble|struggling|hard time) breathing\b",
        r"\bshort(ness)? of breath\b",
        r"\bchoking\b",
        r"\b(lips|face) (are |is |turning )?(blue|turning blue)\b",
    ]),
    ("stroke", EMERGENCY_MESSAGE, [
        r"\bstroke\b",
        r"\bface (is )?drooping\b",
        r"\bslurred speech\b",
        r"\bslurring\b",
        r"\bsudden(ly)? (numb|weak)",
        r"\bone side of my (body|face)\b",
    ]),
    ("bleeding", EMERGENCY_MESSAGE, [
        r"\bbleeding (heavily|a lot|badly)\b",
        r"\b(won'?t|can'?t|will not|cannot) stop bleeding\b",
        r"\b(coughing|vomiting|throwing) up blood\b",
        r"\bvomiting blood\b",
    ]),
    ("consciousness", EMERGENCY_MESSAGE, [
        r"\bpassed out\b",
        r"\bfaint(ed|ing)\b",
        r"\bunconscious\b",
        r"\bunresponsive\b",
        r"\bseizures?\b",
        r"\bconvuls",
    ]),
    ("overdose", EMERGENCY_MESSAGE, [
        r"\boverdos",
        r"\bpoison(ed|ing)\b",
    ]),
    ("anaphylaxis", EMERGENCY_MESSAGE, [
        r"\banaphyla",
        r"\bthroat (is )?(closing|swelling|swollen)\b",
        r"\b(tongue|lips) (is |are )?(swelling|swollen)\b",
    ]),
]

_COMPILED_RULES = [
    (category, message, [re.compile(p) for p in patterns])
    for category, message, patterns in _RED_FLAG_RULES
]


def _normalize(text: str) -> str:
    """Lowercase, straighten curly apostrophes, and collapse whitespace."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text).strip()


def check_red_flags(text: str) -> Optional[RedFlag]:
    """Return a RedFlag if the text mentions an emergency symptom, else None."""
    if not text:
        return None
    normalized = _normalize(text)
    for category, message, patterns in _COMPILED_RULES:
        if any(p.search(normalized) for p in patterns):
            return RedFlag(category=category, message=message)
    return None


# Training.csv symptoms that match the emergency categories above. The phrase
# rules see only what they were written for; this catches typos and paraphrases
# that symptom extraction understands ("chest pian", "my chest hurts").
EMERGENCY_SYMPTOMS = {
    "chest_pain": "cardiac",
    "breathlessness": "breathing",
    "slurred_speech": "stroke",
    "weakness_of_one_body_side": "stroke",
    "stomach_bleeding": "bleeding",
    "blood_in_sputum": "bleeding",
    "coma": "consciousness",
}


def check_symptom_red_flags(symptoms) -> Optional[RedFlag]:
    """Return a RedFlag if any extracted symptom is an emergency, else None."""
    for symptom in symptoms:
        if symptom in EMERGENCY_SYMPTOMS:
            return RedFlag(category=EMERGENCY_SYMPTOMS[symptom], message=EMERGENCY_MESSAGE)
    return None


def with_disclaimer(response: str, tag: str) -> str:
    """Append the medical disclaimer to any health-related response."""
    if tag in TRIAGE_TAGS and DISCLAIMER not in response:
        return f"{response}\n{DISCLAIMER}"
    return response
