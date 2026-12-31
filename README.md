# diagnosisbot_MSIT_Project
 AI diagnosis Chatbot

# TriageBot
A Triage AI Chatbot that uses Disease and Symptom data to help diagnose what a User may be suffering from, and provide some treatment options.

This is a chatbot which works with tensorflow 2.1 and higher.<br>
It uses disease data from Kaggle.com on Diseases and Symptoms, which is contained in MySQL and CSV versions.<br>
The intents.json contains the intitial patterns and responses for the chatbot to interact with the User. Messages are matched to them with a local sentence-embedding model.<br>
Messages it does not understand are saved in src/db/misunderstood.jsonl, without names, numbers or other words it does not know. Versions before Phase 5 saved the raw text in src/db/exceptions.txt; delete that file if you no longer need it.<br>

Install the requirements into the venv:
```.venv/Scripts/python.exe -m pip install -r requirements.txt```
The first run downloads the embedding model (about 90 MB).

Dataset is from: https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset
The source_data folder contains the original datasets in CSV format as well as the testing and training data files.

## Load the data
The current Chatbot runs off a MySQL database, and falls back to the bundled CSV files if MySQL is not available.
Copy src/env-template to src/.env and fill in your MySQL credentials. Set TRIAGEBOT_DATA_SOURCE=csv to always use the CSV files.
From a MySQL Workbench run the files in the sql_scripts directory
- Create Table Script
- Insert the necessary data
- If your database was loaded before the treatment fix, also run 03_fix_treatment_names.sql

## Better conversations with Claude (optional)
By default everything runs on your machine. If you turn Claude on, it understands free-form descriptions and follow-up questions, and explains the results. The disease matching still comes from the local symptom model, and the disease information from your database.

1. Get an API key from https://platform.claude.com and set ANTHROPIC_API_KEY in src/.env. Never commit that file.
2. Set TRIAGEBOT_ASSISTANT=claude in src/.env.

**Privacy and cost:** with Claude on, your messages and up to 10 earlier exchanges are sent to Anthropic's API, and usage is billed to your key. The default model, Claude Opus 5.6, needs 30-day data retention on Anthropic's side. Messages that trigger the built-in emergency check are never sent, and neither is simple small talk such as "hello".

If Claude cannot be reached, the chatbot says so and answers locally. To use another Claude model, set TRIAGEBOT_CLAUDE_MODEL.

## Running the Chatbot
Run the Chatbot using the Python script, which loads the disease data from MySQL and the Patterns and Responses from the intents.json file
From a Workbench run the chatbot.py script
Or from the command line, in the Python venv
` <path>/.venv/Scripts/python.exe src/chatbot.py `
Or when in the venv
` python .\src\chatbot.py `


## Running the Web App
The same chatbot also runs as a web page:
```
.venv/Scripts/python.exe src/web_app.py
```
Then open http://127.0.0.1:8000. Press Ctrl+C to stop it.

- Only your own computer can open it by default. To change the address, set TRIAGEBOT_WEB_HOST and TRIAGEBOT_WEB_PORT in src/.env.
- There are no accounts or cookies. A conversation is kept in memory only: it is gone when the app stops, and is forgotten after 30 minutes without messages, or when you press "New conversation". Reloading the page starts a new one.
- Messages it does not understand are only saved if you set TRIAGEBOT_WEB_LOG=on. The page then says so.
- One visitor can send 10 messages a minute and 100 an hour. For this, addresses are kept in memory for up to an hour. Someone who describes an emergency gets the emergency message even over the limit.
- Claude answers at most 200 web messages in 24 hours, for all visitors together; after that the answers are local. Set TRIAGEBOT_CLAUDE_DAILY_LIMIT to change this. The count starts again when the app restarts, so also set a spending limit in the Claude Console.
- The app only answers to the names localhost and 127.0.0.1, and to TRIAGEBOT_WEB_HOST. List any other names or addresses in TRIAGEBOT_WEB_NAMES.
- The admin commands only work in the command-line version.

**It is not ready for the public internet yet.** It needs HTTPS and hosting setup first, see Phase 6 in [docs/upgrade_plan.md](docs/upgrade_plan.md).

## Interactions
Feel free to check on the chatbot, ask about diseases, or tell it how you are feeling.

Commands you can type at the prompt:

| Command | What it does |
|---|---|
| `/help` | Show the list of commands |
| `/bye` | Exit the chatbot |
| `/retrain` | Admin: retrain the symptom model and reload all data |
| `/add_disease\|<name>\|<description>` | Admin: add a disease to the MySQL database |
| `/remove_disease\|<name>` | Admin: remove a disease from the MySQL database |

## Running the Tests
From the project root, run all the tests:
```
.venv/Scripts/python.exe -m pytest
```
The tests use the CSV files or a fake connection, so they do not need MySQL and never change your database. They never call the Claude API either.

Useful options:

| Add to the command | What it does |
|---|---|
| `-m "not slow"` | Only the fast tests, which do not load the real models |
| `-m slow` | Only the tests that use the real symptom and embedding models |
| `src/tests/test_symptoms.py` | Only one file |
| `-k thyroid` | Only tests whose name or inputs contain a word |
| `-v` | List each test by name |
| `-x` | Stop at the first failure |

The slow tests download the embedding model (about 90 MB) if it is not already on your machine.

To measure how accurate the symptom model is, run the evaluation (about 40 seconds):
```
.venv/Scripts/python.exe src/evaluate_symptom_model.py
```
It updates the CSV files in docs/evaluation. See [docs/evaluation/README.md](docs/evaluation/README.md) for the results and what they mean.
