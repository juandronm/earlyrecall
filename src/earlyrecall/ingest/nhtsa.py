"""NHTSA complaints and recalls ingest (full backfill or daily) from the FLAT_CMPL and
FLAT_RCL_PRE_2010 / FLAT_RCL_POST_2010 flat files.

Field layouts (tab-delimited, dates YYYYMMDD):
https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt and https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt
Run with: uv run earlyrecall ingest --source nhtsa [--backfill]
"""

import io
import time
import zipfile
from collections.abc import Callable, Iterable, Iterator
from datetime import date
from pathlib import Path

import httpx
import psycopg

from earlyrecall.config import Settings

CMPL_URLS = ("https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip",)
# NHTSA split FLAT_RCL.zip (now 404) by report date; record_ids do not overlap (checked 2026-11).
RCL_URLS = (
    "https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_PRE_2010.zip",
    "https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip",
)
ENCODING = "utf-8"  # checked: every non-ASCII line in the file decodes as UTF-8

# Table columns in the order parse_complaint returns them (visible_date is computed by Postgres).
COLUMNS = (
    "cmplid", "odino", "mfr_name", "make", "model", "model_year", "crash", "fail_date", "fire",
    "injured", "deaths", "component", "state", "vin", "added_date", "received_date", "miles",
    "description", "complaint_type",
)  # fmt: skip

RECALL_COLUMNS = (
    "record_id", "campaign_no", "make", "model", "model_year", "component", "mfr_name",
    "recall_type", "potentially_affected", "influenced_by", "received_date", "added_date",
    "defect_summary", "consequence", "corrective_action", "notes",
)  # fmt: skip

Row = tuple[object, ...]


def _text(v: str) -> str | None:
    return v.strip() or None


def _int(v: str) -> int | None:
    v = v.strip()
    return int(v) if v.isdigit() else None


def _date(v: str) -> date | None:
    v = v.strip()
    try:
        return date(int(v[:4]), int(v[4:6]), int(v[6:8])) if len(v) == 8 else None
    except ValueError:  # NHTSA has zero-filled parts like 20190000
        return None


def _yn(v: str) -> bool | None:
    return {"Y": True, "N": False}.get(v.strip().upper())


def parse_complaint(line: str) -> Row | None:
    """One FLAT_CMPL line -> a row in COLUMNS order, or None if it lacks an id or dates."""
    f = line.rstrip("\r\n").split("\t")
    if len(f) < 21:
        return None
    year = _int(f[5])
    row = (
        _text(f[0]), _text(f[1]), _text(f[2]), _text(f[3]), _text(f[4]),
        None if year == 9999 else year,
        _yn(f[6]), _date(f[7]), _yn(f[8]), _int(f[9]), _int(f[10]), _text(f[11]),
        _text(f[13]), _text(f[14]), _date(f[15]), _date(f[16]), _int(f[17]),
        _text(f[19]), _text(f[20]),
    )  # fmt: skip
    # cmplid, odino, added_date and received_date are NOT NULL in the table
    if None in (row[0], row[1], row[14], row[15]):
        return None
    return row


def parse_recall(line: str) -> Row | None:
    """One FLAT_RCL line -> a row in RECALL_COLUMNS order, or None if it lacks an id or date."""
    f = line.rstrip("\r\n").split("\t")
    if len(f) < 23:
        return None
    year = _int(f[4])
    row = (
        _int(f[0]), _text(f[1]), _text(f[2]), _text(f[3]), None if year == 9999 else year,
        _text(f[6]), _text(f[7]), _text(f[10]), _int(f[11]), _text(f[13]),
        _date(f[15]), _date(f[16]), _text(f[19]), _text(f[20]), _text(f[21]), _text(f[22]),
    )  # fmt: skip
    # record_id, campaign_no and received_date are NOT NULL in the table
    if None in (row[0], row[1], row[10]):
        return None
    return row


def _load(
    conn: psycopg.Connection,
    table: str,
    key: str,
    columns: tuple[str, ...],
    parse: Callable[[str], Row | None],
    lines: Iterable[str],
) -> tuple[int, int, date | None]:
    """COPY lines into a staging table, then insert rows with new keys. Does not commit.

    Every run offers the whole file and ON CONFLICT drops rows already loaded. No added_date
    filter: a row NHTSA publishes late with an old added_date would be lost silently.
    Returns (rows added, lines skipped, max added_date seen).
    """
    cols = ", ".join(columns)
    skipped = 0
    with conn.cursor() as cur:
        cur.execute(f"CREATE TEMP TABLE stage AS SELECT {cols} FROM {table} WITH NO DATA")
        with cur.copy(f"COPY stage ({cols}) FROM STDIN") as copy:
            for line in lines:
                row = parse(line)
                if row is None:
                    skipped += 1
                else:
                    copy.write_row(row)
        # shortcut: NHTSA can edit rows later and DO NOTHING keeps the first version;
        # switch to DO UPDATE when the daily ingest needs to pick up edits.
        cur.execute(
            f"INSERT INTO {table} ({cols}) SELECT {cols} FROM stage ON CONFLICT ({key}) DO NOTHING"
        )
        added = cur.rowcount
        cur.execute("SELECT max(added_date) FROM stage")
        watermark = cur.fetchone()[0]  # type: ignore[index]
        cur.execute("DROP TABLE stage")
    return added, skipped, watermark


Loader = Callable[[psycopg.Connection, Iterable[str]], tuple[int, int, date | None]]


def load_complaints(conn: psycopg.Connection, lines: Iterable[str]) -> tuple[int, int, date | None]:
    return _load(conn, "complaints", "cmplid", COLUMNS, parse_complaint, lines)


def load_recalls(conn: psycopg.Connection, lines: Iterable[str]) -> tuple[int, int, date | None]:
    return _load(conn, "recalls", "record_id", RECALL_COLUMNS, parse_recall, lines)


TRIES = 3


def download(url: str, dest: Path, force: bool = False) -> Path:
    """Download url to dest unless it is already there (or `force`). Writes to .part first so a
    cut-off download is never mistaken for a complete file. Retries 429 and 5xx with backoff."""
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(TRIES):
        with httpx.stream("GET", url, timeout=60, follow_redirects=True) as r:
            retry = r.status_code == 429 or r.status_code >= 500
            if not (retry and attempt < TRIES - 1):
                r.raise_for_status()
                with part.open("wb") as fh:
                    for chunk in r.iter_bytes(1 << 20):
                        fh.write(chunk)
                break
        time.sleep(2**attempt)
    part.replace(dest)
    return dest


def _zip_lines(path: Path) -> Iterator[str]:
    with zipfile.ZipFile(path) as zf:
        (name,) = zf.namelist()
        with zf.open(name) as raw:
            yield from io.TextIOWrapper(raw, encoding=ENCODING, errors="replace", newline="\n")


def _ingest(
    source: str, urls: tuple[str, ...], loader: Loader, settings: Settings, backfill: bool
) -> int:
    """Load a source's flat files as one run and log it in ingest_runs. Returns rows added.

    Backfill loads the cached files. A daily run downloads fresh copies (the NHTSA API cannot
    list complaints by date); either way only rows with new ids are added.
    """
    dsn = settings.database_url.replace("+psycopg", "", 1)
    with psycopg.connect(dsn) as conn:
        run_id = conn.execute(
            "INSERT INTO ingest_runs (source) VALUES (%s) RETURNING id", (source,)
        ).fetchone()[0]  # type: ignore[index]
        conn.commit()  # the run row survives even if the download or load fails
        try:
            # download every file before loading, so a failed download loads nothing
            paths = [
                download(url, settings.data_dir / url.rsplit("/", 1)[-1], force=not backfill)
                for url in urls
            ]
            lines = (line for path in paths for line in _zip_lines(path))
            added, skipped, watermark = loader(conn, lines)
            # clock_timestamp, not now(): now() is when the transaction began, not ended
            conn.execute(
                "UPDATE ingest_runs SET finished_at = clock_timestamp(), status = 'ok',"
                " rows_added = %s, watermark = %s WHERE id = %s",
                (added, watermark, run_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            conn.execute(
                "UPDATE ingest_runs SET finished_at = clock_timestamp(), status = 'failed'"
                " WHERE id = %s",
                (run_id,),
            )
            conn.commit()
            raise
    print(f"{source}: {added} added, {skipped} lines skipped, watermark {watermark}")
    return added


def ingest_nhtsa(backfill: bool = False, settings: Settings | None = None) -> int:
    """Load NHTSA complaints and recalls. Returns total rows added."""
    settings = settings or Settings()
    added = _ingest("nhtsa_complaints", CMPL_URLS, load_complaints, settings, backfill)
    return added + _ingest("nhtsa_recalls", RCL_URLS, load_recalls, settings, backfill)
