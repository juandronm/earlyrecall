import contextlib
import time
import zipfile
from collections.abc import Callable, Iterable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest

from earlyrecall.config import Settings
from earlyrecall.ingest import nhtsa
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


def rcl_line(
    record_id: str, *, year: str = "2021", received: str = "20220301", added: str = "20220310"
) -> str:
    f = [""] * 29
    f[0], f[1], f[2], f[3], f[4] = record_id, "22V123000", "FORD", "ESCAPE", year
    f[6], f[7], f[10], f[11] = "SERVICE BRAKES, HYDRAULIC", "Ford Motor Company", "V", "15000"
    f[13], f[15], f[16] = "MFR", received, added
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


def fake_stream(statuses: list[int]) -> tuple[Callable[..., Any], list[int]]:
    """Stand-in for httpx.stream that answers with the given statuses in order."""
    calls: list[int] = []

    @contextlib.contextmanager
    def stream(method: str, url: str, **_: object) -> Iterator[httpx.Response]:
        status = statuses[len(calls)]
        calls.append(status)
        yield httpx.Response(status, content=b"data", request=httpx.Request(method, url))

    return stream, calls


def test_download_retries_429_and_5xx(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    stream, calls = fake_stream([503, 429, 200])
    sleeps: list[float] = []
    monkeypatch.setattr(httpx, "stream", stream)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    dest = nhtsa.download("https://x/f.zip", tmp_path / "f.zip")
    assert dest.read_bytes() == b"data"
    assert (calls, sleeps) == ([503, 429, 200], [1, 2])


def test_download_gives_up_and_leaves_no_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stream, calls = fake_stream([503, 503, 503, 200])
    monkeypatch.setattr(httpx, "stream", stream)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises(httpx.HTTPStatusError):
        nhtsa.download("https://x/f.zip", tmp_path / "f.zip")
    assert len(calls) == nhtsa.TRIES
    assert not (tmp_path / "f.zip").exists()


@pytest.fixture
def runs(pg: psycopg.Connection) -> Iterator[psycopg.Connection]:
    """_ingest commits, so its ingest_runs rows are deleted by hand afterwards."""
    yield pg
    pg.rollback()
    pg.execute("DELETE FROM ingest_runs WHERE source = 'test_ingest'")
    pg.commit()


def last_run(conn: psycopg.Connection) -> tuple[object, ...] | None:
    return conn.execute(
        "SELECT status, rows_added, watermark FROM ingest_runs"
        " WHERE source = 'test_ingest' ORDER BY id DESC LIMIT 1"
    ).fetchone()


@pytest.mark.db
def test_ingest_loads_every_file_as_one_ok_run(runs: psycopg.Connection, tmp_path: Path) -> None:
    # two files, like the pre- and post-2010 recall files
    for name, text in [("A", "a\nb\n"), ("B", "c\nd\n")]:
        with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as zf:
            zf.writestr(f"{name}.txt", text)
    seen: list[str] = []

    def loader(_: psycopg.Connection, lines: Iterable[str]) -> tuple[int, int, date | None]:
        seen.extend(lines)
        return len(seen), 0, date(2022, 1, 10)

    settings = Settings(data_dir=tmp_path)
    urls = ("https://x/A.zip", "https://x/B.zip")
    # backfill uses the cached A.zip and B.zip, so nothing is downloaded
    assert nhtsa._ingest("test_ingest", urls, loader, settings, True) == 4
    assert seen == ["a\n", "b\n", "c\n", "d\n"]
    assert last_run(runs) == ("ok", 4, date(2022, 1, 10))


@pytest.mark.db
def test_ingest_marks_failed_download_without_watermark(
    runs: psycopg.Connection, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(*_: object, **__: object) -> Path:
        raise httpx.ConnectError("NHTSA down")

    monkeypatch.setattr(nhtsa, "download", broken)
    with pytest.raises(httpx.ConnectError):
        nhtsa._ingest("test_ingest", ("https://x/T.zip",), load_complaints, Settings(), False)
    assert last_run(runs) == ("failed", 0, None)
