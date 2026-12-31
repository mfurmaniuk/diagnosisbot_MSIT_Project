"""Tests for the data layer: source selection, fallback, and name clean-up."""

import pytest
from mysql.connector import Error

import data_layer

DISEASES = [("Malaria", "From MySQL"), ("Osteoarthristis", "Joints")]
TREATMENTS = [("Malaria", "a", "b", "c", "d")]


class FakeCursor:
    def __init__(self, results, error=None):
        self.results = list(results)
        self.error = error
        self.deleted = []

    def execute(self, sql, params=None):
        if self.error:
            raise self.error

    def executemany(self, sql, params):
        self.deleted.extend(params)

    def fetchall(self):
        return self.results.pop(0)

    def close(self):
        pass


class FakeConnection:
    def is_connected(self):
        return True

    def commit(self):
        pass

    def close(self):
        pass


@pytest.fixture
def use_mysql(monkeypatch):
    """Select MySQL mode and serve the given query results from a fake server."""
    monkeypatch.delenv("TRIAGEBOT_DATA_SOURCE", raising=False)

    def _use(*results, error=None, connected=True):
        cursor = FakeCursor(results, error)
        pair = (FakeConnection(), cursor) if connected else (None, None)
        monkeypatch.setattr(data_layer, "mysql_db_connection", lambda: pair)
        return cursor

    return _use


def test_mysql_is_the_default_source(use_mysql):
    use_mysql(DISEASES, TREATMENTS)
    diseases, treatments = data_layer.load_lookup_data()
    assert diseases == [("Malaria", "From MySQL"), ("Osteoarthritis", "Joints")]
    assert treatments == TREATMENTS


@pytest.mark.parametrize("failure", [
    {"connected": False},
    {"error": Error("table missing")},
])
def test_falls_back_to_csv_when_mysql_fails(use_mysql, capsys, failure):
    use_mysql(**failure)
    diseases, treatments = data_layer.load_lookup_data()
    assert len(diseases) == len(treatments) == 41
    assert "using the bundled CSV data" in capsys.readouterr().out


def test_falls_back_to_csv_when_a_table_is_empty(use_mysql):
    use_mysql(DISEASES, [])
    diseases, treatments = data_layer.load_lookup_data()
    assert len(diseases) == len(treatments) == 41


def test_csv_mode_never_touches_mysql(monkeypatch):
    def fail():
        raise AssertionError("MySQL should not be used")

    monkeypatch.setenv("TRIAGEBOT_DATA_SOURCE", "csv")
    monkeypatch.setattr(data_layer, "mysql_db_connection", fail)
    assert len(data_layer.load_lookup_data()[0]) == 41


def test_unknown_source_is_rejected(monkeypatch):
    monkeypatch.setenv("TRIAGEBOT_DATA_SOURCE", "mongodb")
    with pytest.raises(ValueError):
        data_layer.load_lookup_data()


def test_conflicting_treatments_are_dropped_with_a_warning(use_mysql, capsys):
    use_mysql(DISEASES, TREATMENTS + [("Hyperthyroidism", "1", "2", "3", "4"),
                                      ("hyperthyroidism", "5", "6", "7", "8")])
    _, treatments = data_layer.load_lookup_data()
    assert treatments == TREATMENTS
    assert "03_fix_treatment_names.sql" in capsys.readouterr().out


@pytest.mark.parametrize("name, expected", [
    ("Dimorphic hemmorhoids(piles)", "Dimorphic hemorrhoids (piles)"),
    ("Dimorphic Hemorrhoids - Piles", "Dimorphic hemorrhoids (piles)"),
    ("Vertigo - Paroymsal  Positional Vertigo", "Paroxysmal positional vertigo"),
    ("Paralysis - Brain Hemmorrhage", "Paralysis (brain hemorrhage)"),
    ("Diabetes ", "Diabetes"),
    ("Something New", "Something New"),
])
def test_canonical_disease_name(name, expected):
    assert data_layer.canonical_disease_name(name) == expected


def test_remove_disease_matches_the_stored_spelling(use_mysql):
    cursor = use_mysql([(1, "Malaria"), (9, "Osteoarthristis")])
    data_layer.remove_disease("osteoarthritis")
    assert cursor.deleted == [(9,)]


def test_remove_unknown_disease_deletes_nothing(use_mysql, capsys):
    cursor = use_mysql([(1, "Malaria")])
    data_layer.remove_disease("Nope")
    assert cursor.deleted == []
    assert "No disease named" in capsys.readouterr().out
