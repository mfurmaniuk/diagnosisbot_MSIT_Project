"""Data layer: disease descriptions and treatment precautions.

MySQL is the default source. If it cannot be used, both tables come from the
bundled CSV files instead, so the bot never mixes the two. Set
TRIAGEBOT_DATA_SOURCE=csv to skip MySQL entirely.
"""

import os
import re
from collections import Counter

import mysql.connector
import pandas as pd
from dotenv import load_dotenv
from mysql.connector import Error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

_DESCRIPTION_DIR = os.path.join(BASE_DIR, "db", "source_data", "chatbot-symptom-description")
DESCRIPTION_CSV = os.path.join(_DESCRIPTION_DIR, "symptom_Description.csv")
PRECAUTION_CSV = os.path.join(_DESCRIPTION_DIR, "symptom_precaution.csv")
SEVERITY_CSV = os.path.join(_DESCRIPTION_DIR, "Symptom_severity.csv")

# Training.csv, the lookup CSVs and MySQL spell some diseases differently.
# Every known variant maps to one display name.
_NAME_VARIANTS = {
    "Dimorphic hemorrhoids (piles)": ["Dimorphic hemmorhoids(piles)",
                                      "Dimorphic hemorrhoids(piles)"],
    "Paroxysmal positional vertigo": ["(vertigo) Paroymsal  Positional Vertigo"],
    "Paralysis (brain hemorrhage)": ["Paralysis - Brain Hemmorrhage"],
    "Peptic ulcer disease": ["Peptic ulcer diseae"],
    "Alcoholic hepatitis": ["Alcohol Hepatitis"],
    "Osteoarthritis": ["Osteoarthristis"],
}


# Everyday names people use for diseases in the data: {alias: display name}.
COMMON_NAMES = {
    "piles": "Dimorphic hemorrhoids (piles)",
    "hemorrhoids": "Dimorphic hemorrhoids (piles)",
    "haemorrhoids": "Dimorphic hemorrhoids (piles)",
    "vertigo": "Paroxysmal positional vertigo",
    "BPPV": "Paroxysmal positional vertigo",
    "paralysis": "Paralysis (brain hemorrhage)",
    "brain hemorrhage": "Paralysis (brain hemorrhage)",
    "peptic ulcer": "Peptic ulcer disease",
    "stomach ulcer": "Peptic ulcer disease",
    "UTI": "Urinary tract infection",
    "chickenpox": "Chicken pox",
    "asthma": "Bronchial Asthma",
    "TB": "Tuberculosis",
    "high blood pressure": "Hypertension",
    "acid reflux disease": "GERD",
    "underactive thyroid": "Hypothyroidism",
    "overactive thyroid": "Hyperthyroidism",
}


def _name_key(name):
    return " ".join(re.findall(r"[a-z0-9]+", name.lower()))


_CANONICAL_NAMES = {
    _name_key(variant): display
    for display, variants in _NAME_VARIANTS.items()
    for variant in [display, *variants]
}


def canonical_disease_name(name):
    """Return one consistent display name for a disease, whatever its source."""
    return _CANONICAL_NAMES.get(_name_key(name), " ".join(name.split()))


# --- MySQL connection ---------------------------------------------------------

def mysql_db_connection():
    """Connect to the MySQL database using credentials from environment variables."""
    try:
        connection = mysql.connector.connect(
            host=os.getenv('MYSQL_SERVER'),
            database=os.getenv('MYSQL_DB'),
            user=os.getenv('MYSQL_USERNAME'),
            password=os.getenv('MYSQL_PASSWORD'),
            connection_timeout=5,
        )
        if connection.is_connected():
            cursor = connection.cursor(buffered=True)
            return connection, cursor
    except Error as e:
        print("Error while connecting to MySQL", e)
    return None, None


def close_db_connection(connection, cursor):
    """Close the MySQL connection and cursor."""
    try:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()
    except Error as e:
        print("Error while closing MySQL connection", e)


# --- Reading ------------------------------------------------------------------

def _load_from_mysql():
    """Return (disease rows, treatment rows), or None if MySQL is unusable."""
    connection, cursor = mysql_db_connection()
    if connection is None:
        return None
    try:
        cursor.execute("select DiseaseName, Description from disease order by DiseaseID")
        diseases = cursor.fetchall()
        cursor.execute("select DiseaseName, Immediate, SecondStep, ThirdStep, LongTerm "
                       "from treatment order by TreatmentID")
        treatments = cursor.fetchall()
    except Error as e:
        print("Error while reading from MySQL", e)
        return None
    finally:
        close_db_connection(connection, cursor)
    if not diseases or not treatments:
        print("The MySQL disease or treatment table is empty; run the scripts in sql_scripts/.")
        return None
    return diseases, treatments


def _load_from_csv():
    diseases = pd.read_csv(DESCRIPTION_CSV)[['DiseaseName', 'DiseaseDescription']]
    treatments = pd.read_csv(PRECAUTION_CSV)[
        ['treatment', 'immediate', 'secondstep', 'thirdstep', 'longterm']]
    return (list(diseases.itertuples(index=False, name=None)),
            list(treatments.itertuples(index=False, name=None)))


def _clean(diseases, treatments):
    """Unify disease names and drop treatments that cannot be trusted."""
    diseases = [(canonical_disease_name(name), description or "")
                for name, description in diseases]
    treatments = [(canonical_disease_name(row[0]), *row[1:]) for row in treatments]
    counts = Counter(row[0].lower() for row in treatments)
    ambiguous = sorted({row[0] for row in treatments if counts[row[0].lower()] > 1})
    if ambiguous:
        # Two different treatments under one name means at least one belongs to
        # another disease. No advice is safer than the wrong advice.
        print(f"Warning: ignoring conflicting treatment rows for {', '.join(ambiguous)}. "
              "Run sql_scripts/03_fix_treatment_names.sql to repair the database.")
        treatments = [row for row in treatments if counts[row[0].lower()] == 1]
    return diseases, treatments


def load_lookup_data():
    """Return (disease rows, treatment rows) from MySQL, or from CSV as a fallback.

    Disease rows are (name, description); treatment rows are
    (name, immediate, second step, third step, long term).
    """
    source = os.getenv("TRIAGEBOT_DATA_SOURCE", "mysql").strip().lower()
    if source not in ("mysql", "csv"):
        raise ValueError(f"TRIAGEBOT_DATA_SOURCE must be 'mysql' or 'csv', not {source!r}")
    rows = _load_from_mysql() if source == "mysql" else None
    if rows is None:
        if source == "mysql":
            print("MySQL is not available; using the bundled CSV data instead.")
        rows = _load_from_csv()
    return _clean(*rows)


# The dataset rates these far too low (confusion is a 2, a runny nose a 5).
SEVERITY_CORRECTIONS = {
    "altered sensorium": 7,
    "acute liver failure": 7,
    "bloody stool": 7,
    "yellowing of eyes": 7,
    "yellowish skin": 7,
}


def load_severity():
    """Return {symptom in plain words: severity from 1 to 7}, always from the CSV."""
    severity = {}
    for symptom, level in pd.read_csv(SEVERITY_CSV).itertuples(index=False, name=None):
        name = _name_key(symptom.replace("_", " "))
        severity[name] = max(int(level), severity.get(name, 0))
    severity.update(SEVERITY_CORRECTIONS)
    return severity


# --- Writing ------------------------------------------------------------------

def add_disease(disease, description):
    """Add a new disease to the MySQL database."""
    connection, cursor = mysql_db_connection()
    if connection is None:
        print("Add disease error: no database connection")
        return
    try:
        if connection.is_connected():
            print("Adding new disease: ", disease)
            cursor.execute(
                "insert into disease(DiseaseName, Description) values(%s, %s)",
                (disease, description),
            )
            connection.commit()
            print(f"Added new disease: {disease}")
    except Error as e:
        print("Add disease error: ", e)
    close_db_connection(connection, cursor)


def remove_disease(disease):
    """Remove a disease from the MySQL database."""
    connection, cursor = mysql_db_connection()
    if connection is None:
        print("Remove disease error: no database connection")
        return
    try:
        if connection.is_connected():
            print("Removing disease: ", disease)
            # The bot shows unified names, so match every stored spelling of them.
            cursor.execute("select DiseaseID, DiseaseName from disease")
            wanted = canonical_disease_name(disease).lower()
            ids = [(row_id,) for row_id, name in cursor.fetchall()
                   if canonical_disease_name(name).lower() == wanted]
            if ids:
                cursor.executemany("delete from disease where DiseaseID = %s", ids)
                connection.commit()
                print(f"Removed disease: {disease}")
            else:
                print(f"No disease named {disease}")
    except Error as e:
        print("Remove disease error: ", e)
    close_db_connection(connection, cursor)
