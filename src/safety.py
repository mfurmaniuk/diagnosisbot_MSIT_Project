"""Safety layer for TriageBot.

Pure code, no models: this runs BEFORE any classifier sees the user's input.
If a red-flag phrase is found, the bot replies with an urgent-care message and
the ML pipeline is bypassed entirely.

Design choice: this filter deliberately errs toward false positives, because
missing a real emergency is far worse than over-warning about a non-emergency.
Only a plain denial of a listed warning sign ("no chest pain") is let through,
see remove_denials(). Anything less clear still triggers.
"""

import re
from dataclasses import dataclass
from typing import Optional

from symptoms import tokenize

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


# --- Denied warning signs ---
# A closed grammar on purpose: a denial counts only if the whole clause fits it.
# Signs people can observe. Conclusions ("I'm not having a heart attack") are
# left out, and so is everything about self-harm: those always trigger.
_SIGN = (r"(?:chest (?:pains?|pressure|tightness)|pain in (?:my|the) chest"
         r"|(?:difficulty|trouble) breathing|short(?:ness)? of breath|breathlessness"
         r"|slurred speech|slurring|(?:face|facial) drooping|drooping face"
         r"|(?:weakness|numbness) on one side(?: of (?:my|the) (?:body|face))?"
         r"|fainting|seizures?|convulsions?"
         r"|(?:coughing|vomiting|throwing) up blood|vomiting blood)")
# Harmless symptoms that may share a list with a sign: "no fever or chest pain".
_OTHER = (r"(?:fever|chills|cough|nausea|vomiting|headache|dizziness|rash|confusion|numbness"
          r"|weakness|sweating|stiff neck|vision (?:changes|problems)|blurred vision)")
_NEGATION = (r"(?:no|(?:do not|don'?t) (?:have|feel)|(?:have not|haven'?t) (?:had|got)"
             r"|not (?:having|experiencing|feeling))(?: any)?")
_DENIAL = re.compile(
    # Start of a clause. "No, chest pain" is not a denial: the comma ends the "no".
    r"(?:^|(?<=[.,;!])|(?<=\bbut)|(?<=\band))\s*"
    r"(?:(?:and|but|also|i|i'?m|i am|i have|i'?ve got|there is|there'?s) )*"
    rf"{_NEGATION} (?:{_SIGN}|{_OTHER})"
    # Only "or" and "nor" carry the "no" along: "no fever and chest pain" may
    # well mean that there is chest pain.
    rf"(?: n?or (?:no |any )?(?:{_SIGN}|{_OTHER}))*"
    r"(?: at all| either| whatsoever)?"
    # End of a clause. "No chest pain until today" and "no chest pain?" do not fit.
    r"(?=\s*(?:$|[.,;!])| but\b| and\b)")
_SIGN_PATTERN = re.compile(rf"\b{_SIGN}\b")
# If the rest of the message has any of these, the denial may be partial, out of
# date or taken back ("no chest pain, but my chest feels odd"), so it is ignored.
_DOUBT = re.compile(
    r"\b(?:chest|heart|breath\w*|speech|speak\w*|talk\w*|words|face|arms?|jaw|blood|one side"
    r"|pressure|tight\w*|squeez\w*|crush\w*|heavy|heaviness"
    r"|until|till|unless|except|any ?more|longer|now|yesterday|earlier|before|again|used to"
    r"|started|stopped|gone|went away|comes and goes|wait|actually|kidding|joking|lying|lied"
    r"|more (?:of|like))\b")

DENIAL_REMINDER = ("I understood that you do not have the warning sign you mentioned. If you do, "
                   "or if that changes, call 911 (or your local emergency number) right away.")


def remove_denials(text: str) -> tuple[str, bool]:
    """Cut plainly denied warning signs out of a message.

    Returns (text to check for emergencies, whether anything was cut). When it
    was, show DENIAL_REMINDER, in case the message was misread.
    """
    normalized = _normalize(text)
    remaining = _DENIAL.sub(
        lambda m: " , " if _SIGN_PATTERN.search(m.group()) else m.group(), normalized)
    if remaining == normalized or _DOUBT.search(remaining):
        return text, False
    return remaining, True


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


# --- Urgency ---
# Severity only ever adds urgency. The dataset is too rough to tell anyone that
# their symptoms are harmless, so even the lowest advice names a limit.
SEVERE_LEVEL = 7
MODERATE_LEVEL = 5

SEE_DOCTOR_TODAY = "At least one of these symptoms can be serious: contact a doctor today."
SEE_DOCTOR_SOON = ("Contact a doctor if these symptoms get worse or do not improve within "
                   "a day or two.")
SEE_DOCTOR_IF_LASTING = "See a doctor if this lasts, gets worse, or worries you."


def urgency_advice(symptoms, severity) -> str:
    """Say when to see a doctor, going by the most severe symptom.

    `severity` comes from load_severity(). A symptom it does not have counts as moderate.
    """
    worst = max((severity.get(" ".join(tokenize(s)), MODERATE_LEVEL) for s in symptoms),
                default=MODERATE_LEVEL)
    if worst >= SEVERE_LEVEL:
        return SEE_DOCTOR_TODAY
    return SEE_DOCTOR_SOON if worst >= MODERATE_LEVEL else SEE_DOCTOR_IF_LASTING


def with_disclaimer(response: str, tag: str) -> str:
    """Append the medical disclaimer to any health-related response."""
    if tag in TRIAGE_TAGS and DISCLAIMER not in response:
        return f"{response}\n{DISCLAIMER}"
    return response
