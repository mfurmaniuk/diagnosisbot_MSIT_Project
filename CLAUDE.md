# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Chatbot

Code lives in `src/`; data paths are resolved relative to `src/chatbot.py`, so it can be run from anywhere:

```bash
.venv/Scripts/python.exe src/chatbot.py
```

Web version, on http://127.0.0.1:8000 (`TRIAGEBOT_WEB_HOST` and `TRIAGEBOT_WEB_PORT` change this):

```bash
.venv/Scripts/python.exe src/web_app.py
```

To force symptom-model retraining, delete `src/symptom_model.h5` before running, or use the `/retrain` runtime command. Intent routing needs no training: edits to `intents.json` take effect on restart.

## Running Tests

```bash
.venv/Scripts/python.exe -m pytest            # full suite (config in pytest.ini)
.venv/Scripts/python.exe -m pytest -m "not slow"   # skip tests that load the symptom or embedding model
```

Tests live in `src/tests/`. `conftest.py` provides a stub router and model so `get_response()` can be tested deterministically, forces CSV data (tests never need MySQL), and redirects the misunderstood-message log to a temp dir.

## Safety Layer (`src/safety.py`)

- `check_red_flags(text)` runs **before** any model in `get_response()`. A match returns an emergency (911) or crisis (988) message and bypasses the ML pipeline; it is not logged or added to history. It intentionally over-triggers.
- `remove_denials(text)` runs before it and cuts out plainly denied warning signs ("no chest pain"), so they do not trigger; `DENIAL_REMINDER` is then added to the reply. It is a closed grammar: a clause that does not fit it exactly, any word in `_DOUBT` elsewhere in the message, diagnoses ("not a heart attack") and all self-harm phrases still trigger. When extending it, add must-still-trigger cases to `test_denials.py` first.
- `check_symptom_red_flags(symptoms)` runs right after symptom extraction and catches emergencies the phrase rules miss ("chest pian", "my chest hurts"). Same handling: no logging, no history.
- `with_disclaimer(response, tag)` appends the "not a medical diagnosis" disclaimer to every response whose tag is in `TRIAGE_TAGS`.

- `urgency_advice(symptoms, severity)` says when to see a doctor. It may only add urgency, never reassure: the dataset's severity numbers are rough. `SEVERITY_CORRECTIONS` in `data_layer.py` raises the ones that are dangerously low.
- With Claude on, `check_symptoms` in `claude_assistant.py` applies `check_symptom_red_flags()` again, and Claude can call `show_emergency_message`. Both end the turn with the fixed text, and nothing is added to history.

## Dependencies

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

`transformers` is pinned below 5 so that `huggingface_hub` does not force an `httpx` upgrade. The embedding model (`all-MiniLM-L6-v2`, about 90 MB) downloads on first run and then loads from the local Hugging Face cache.

## Architecture

`get_response()` in `chatbot.py` handles each message in this order:

1. **Red flags** (`safety.py`) on the text without plainly denied warning signs. The router and Claude get the original text.
2. **Symptom extraction** (`symptoms.py`): exact phrases, then the synonyms table `db/symptom_synonyms.json`, then conservative typo matching. Longest phrase wins. No negation handling ("no fever" counts as fever), except for denied warning signs, which are already cut out. Extracted emergency symptoms also stop here.
3. **Intent routing** (`intent_router.py`): cosine similarity between the message and each `intents.json` pattern; the closest pattern's tag wins. Known disease names are masked first so the name does not outweigh the question. Similarity at or below `INTENT_SIMILARITY_THRESHOLD` is rejected and logged (`misunderstood_log.py`). If symptoms were found, the message goes to `symptom_check` unless it clearly asks for disease or treatment info. Only the current message is used for routing; history is only sent to Claude.
4. **Claude, if on** (`claude_assistant.py`): answers everything except small talk at `SMALL_TALK_SIMILARITY` or above. On any failure `AssistantUnavailable` is raised and the steps below answer instead.
5. **Answer**: `symptom_check` uses the Keras symptom model (`symptom_model.py`) and names one disease only at `CLEAR_MATCH_CONFIDENCE` or above, otherwise it lists the top three; `disease_info` and `symptom_info` use lookups. Disease names are matched exactly, never fuzzily, because hypo-/hyperthyroidism differ by two letters.

**Claude layer (`claude_assistant.py`)** is off unless `TRIAGEBOT_ASSISTANT=claude`, because it sends messages to Anthropic's API. Claude may state only what its tools return (`check_symptoms`, `lookup_disease`, `show_emergency_message`); the prompt asks for this, code does not verify it. Code adds the disclaimer. Earlier turns are sent as text only: thinking blocks are valid only in an unchanged conversation, and history drops old turns. Within a turn, append `response.content` unchanged. Run tools only when `stop_reason` is `tool_use`. Tests use a fake client; never call the real API from the test suite.

**Misunderstood log (`misunderstood_log.py`)** writes `src/db/misunderstood.jsonl` (git-ignored) when no intent or no symptom was found. It is an allowlist: only words from the bot's data and a fixed list are kept. Never add names, places or jobs to that list, and never log red-flag messages.

**Data layer (`data_layer.py`)** loads descriptions and treatments from MySQL, falling back to CSV for both if MySQL is unreachable or a table is empty. `canonical_disease_name()` unifies the different spellings used by Training.csv, the CSVs and MySQL; add new variants to `_NAME_VARIANTS`, and everyday names ("piles", "UTI") to `COMMON_NAMES`. `prognosis_labels` stays raw because its order must match the trained model. Conflicting treatment rows for one disease are ignored with a warning.

**Web app (`web_app.py`)** wraps `get_response()` in Flask, served by Waitress; `create_app(ctx)` takes a stub context in tests. Page: `templates/index.html`, `static/chat.js`, `static/style.css`.
- Conversations live in memory only (`ConversationStore`), under a random id that the page sends with each message. No cookies. So run it as **one process** with threads; a second process would not know the conversation.
- Raw messages must never be written to disk or logs. The misunderstood log is off here unless `TRIAGEBOT_WEB_LOG=on`, and the page then says so.
- Limits (`limits.py`): per visitor, one message at a time per conversation, and a cap on Claude (over it, the local pipeline answers). Every new way to turn a message away must go through `refuse()`, so that emergencies still get the 911/988 text.
- Behind a proxy all visitors share one address, so `ProxyFix` is needed before hosting (Phase 6).
- The models are not safe to share between threads, so `LockedPredictor` wraps both. Do not hold a global lock during Claude calls, which take seconds.
- `/api/*` accepts JSON only, which also blocks cross-site posts. Show messages with `textContent`, never `innerHTML`. The content security policy forbids inline scripts and styles.
- Admin commands are handled in `chat()`, so the web app cannot reach them. Keep it that way.

**Special chat commands** (command-line version only, entered at the `Patient:` prompt):
- `/help` — list commands (from `COMMANDS` in `chatbot.py`; also shown at startup)
- `/bye` — exit
- `/retrain` — reload data and retrain model
- `/add_disease|<name>|<description>` — insert into MySQL and reload
- `/remove_disease|<name>` — delete from MySQL and reload

**Symptom model (`symptom_model.py`)** trains on random partial symptom lists drawn from the 304 distinct rows of `Training.csv`. Always drop duplicates before splitting: the raw file repeats each row about 16 times, and every `Testing.csv` row is also in it. After changing the training, run `src/evaluate_symptom_model.py`, update `docs/evaluation/README.md`, and retrain.

## Data Setup

**MySQL (default):** copy `src/env-template` to `src/.env` and fill in the credentials, then run in order from `sql_scripts/`:
1. `01_create_tables_chatbot.sql`
2. `02_all_table_insert.sql`

Databases loaded before Phase 1 also need `03_fix_treatment_names.sql`: Hypothyroidism's treatment was stored under Hyperthyroidism.

**CSV:** set `TRIAGEBOT_DATA_SOURCE=csv` (in `src/.env` or the environment) to skip MySQL. `/add_disease` and `/remove_disease` always write to MySQL, so their changes do not show in this mode.

## Known Issues

- The web app is not ready for the public internet: hosting, HTTPS and proxy setup are Phase 6. It needs roughly 1.5 GB of memory.
- The dataset has no disease prevalence, so rare, serious diseases can rank first for common symptoms ("headache and vomiting" gives brain hemorrhage at about 60%).
- Symptom extraction ignores negation, except for plainly denied warning signs. Misspelled denials ("no chest pian") still give the emergency message.
