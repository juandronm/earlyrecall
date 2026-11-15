from datetime import date

import psycopg
import pytest

from earlyrecall.ingest.nhtsa import (
    COLUMNS,
    RECALL_COLUMNS,
    load_complaints,
    load_recalls,
    parse_complaint,
    parse_recall,
)


def line(
    cmplid: str, *, year: str = "2021", added: str = "20220105", received: str = "20220103"
) -> str:
    f = [""] * 51
    f[0], f[1], f[2], f[3], f[4], f[5] = (
        cmplid,
        "11400001",
        "Ford Motor Company",
        "FORD",
        "ESCAPE",
        year,
    )
    f[6], f[7], f[8], f[9], f[10], f[11] = "N", "20211230", "Y", "1", "0", "SERVICE BRAKES"
    f[13], f[14], f[15], f[16], f[17] = "TX", "1FMCU9G6XM", added, received, "12000"
    f[19], f[20] = "BRAKE PEDAL WENT TO THE FLOOR.", "IVOQ"
    return "\t".join(f) + "\r\n"


def test_parse_maps_fields() -> None:
    row = dict(zip(COLUMNS, parse_complaint(line("T00000001")) or (), strict=True))
    assert row["cmplid"] == "T00000001"
    assert row["model_year"] == 2021
    assert (row["crash"], row["fire"], row["injured"]) == (False, True, 1)
    assert row["added_date"] == date(2022, 1, 5)
    assert row["received_date"] == date(2022, 1, 3)
    assert row["fail_date"] == date(2021, 12, 30)
    assert row["description"] == "BRAKE PEDAL WENT TO THE FLOOR."
    assert row["complaint_type"] == "IVOQ"


def test_parse_unknown_year_and_bad_dates() -> None:
    row = dict(zip(COLUMNS, parse_complaint(line("T1", year="9999")) or (), strict=True))
    assert row["model_year"] is None
    assert parse_complaint(line("T2", received="20190000")) is None  # received date is required
    assert parse_complaint("too\tshort\n") is None


@pytest.mark.db
def test_load_is_idempotent(pg: psycopg.Connection) -> None:
    lines = [line("T00000001"), line("T00000002", added="20220110"), "bad\n"]
    assert load_complaints(pg, lines) == (2, 1, date(2022, 1, 10))
    assert load_complaints(pg, lines)[0] == 0
    visible = pg.execute(
        "SELECT visible_date FROM complaints WHERE cmplid = 'T00000002'"
    ).fetchone()
    assert visible == (date(2022, 1, 10),)  # later of received and added


def rcl_line(record_id: str, *, year: str = "2021", received: str = "20220301") -> str:
    f = [""] * 29
    f[0], f[1], f[2], f[3], f[4] = record_id, "22V123000", "FORD", "ESCAPE", year
    f[6], f[7], f[10], f[11] = "SERVICE BRAKES, HYDRAULIC", "Ford Motor Company", "V", "15000"
    f[13], f[15], f[16] = "MFR", received, "20220310"
    f[19], f[20], f[21], f[22] = "BRAKE LINE MAY LEAK.", "CRASH RISK.", "REPLACE LINE.", "NOTE"
    return "\t".join(f) + "\r\n"


def test_parse_recall_maps_fields() -> None:
    row = dict(zip(RECALL_COLUMNS, parse_recall(rcl_line("900001")) or (), strict=True))
    assert row["record_id"] == 900001
    assert row["campaign_no"] == "22V123000"
    assert row["component"] == "SERVICE BRAKES, HYDRAULIC"
    assert (row["recall_type"], row["potentially_affected"]) == ("V", 15000)
    assert row["received_date"] == date(2022, 3, 1)
    assert row["added_date"] == date(2022, 3, 10)
    assert row["defect_summary"] == "BRAKE LINE MAY LEAK."
    assert row["notes"] == "NOTE"


def test_parse_recall_unknown_year_and_bad_dates() -> None:
    row = dict(zip(RECALL_COLUMNS, parse_recall(rcl_line("1", year="9999")) or (), strict=True))
    assert row["model_year"] is None
    assert parse_recall(rcl_line("2", received="")) is None  # received date is required
    assert parse_recall(rcl_line("x")) is None  # record id must be numeric
    assert parse_recall("too\tshort\n") is None


@pytest.mark.db
def test_load_recalls_is_idempotent(pg: psycopg.Connection) -> None:
    lines = [rcl_line("900001"), rcl_line("900002"), "bad\n"]
    assert load_recalls(pg, lines) == (2, 1, date(2022, 3, 10))
    assert load_recalls(pg, lines)[0] == 0
