"""NHTSA complaints and recalls ingest (full backfill or daily) from the FLAT_CMPL and FLAT_RCL
flat files.

Field layouts (tab-delimited, dates YYYYMMDD):
https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt and https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt
Run with: uv run python -m earlyrecall.ingest.nhtsa [--backfill]
"""

import io
import zipfile
from collections.abc import Callable, Iterable, Iterator
from datetime import date
from pathlib import Path

import httpx
import psycopg

from earlyrecall.config import Settings

CMPL_URL = "https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip"
RCL_URL = "https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL.zip"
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
    since: date | None = None,
) -> tuple[int, int, date | None]:
    """COPY lines into a staging table, then insert rows with new keys. Does not commit.

    With `since`, only rows added on or after that day are inserted (>= so rows NHTSA added
    later on the watermark day are not lost; ON CONFLICT drops the ones already loaded).
    Returns (rows added, lines skipped, max added_date seen, or `since` if none).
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
        # recalls.added_date can be NULL; keep those rows, ON CONFLICT dedupes them
        cur.execute(
            f"INSERT INTO {table} ({cols}) SELECT {cols} FROM stage"
            " WHERE %(since)s::date IS NULL OR added_date >= %(since)s OR added_date IS NULL"
            f" ON CONFLICT ({key}) DO NOTHING",
            {"since": since},
        )
        added = cur.rowcount
        cur.execute("SELECT max(added_date) FROM stage")
        watermark = cur.fetchone()[0]  # type: ignore[index]
        cur.execute("DROP TABLE stage")
    return added, skipped, watermark or since


Loader = Callable[[psycopg.Connection, Iterable[str], date | None], tuple[int, int, date | None]]


def load_complaints(
    conn: psycopg.Connection, lines: Iterable[str], since: date | None = None
) -> tuple[int, int, date | None]:
    return _load(conn, "complaints", "cmplid", COLUMNS, parse_complaint, lines, since)


def load_recalls(
    conn: psycopg.Connection, lines: Iterable[str], since: date | None = None
) -> tuple[int, int, date | None]:
    return _load(conn, "recalls", "record_id", RECALL_COLUMNS, parse_recall, lines, since)


def last_watermark(conn: psycopg.Connection, source: str) -> date | None:
    """The newest watermark of a successful run for this source, or None if there is none."""
    row = conn.execute(
        "SELECT max(watermark) FROM ingest_runs WHERE source = %s AND status = 'ok'", (source,)
    ).fetchone()
    return row[0] if row else None


def download(url: str, dest: Path, force: bool = False) -> Path:
    """Download url to dest unless it is already there (or `force`). Writes to .part first so a
    cut-off download is never mistaken for a complete file."""
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, timeout=60, follow_redirects=True) as r:
        r.raise_for_status()
        with part.open("wb") as fh:
            for chunk in r.iter_bytes(1 << 20):
                fh.write(chunk)
    part.replace(dest)
    return dest


def _zip_lines(path: Path) -> Iterator[str]:
    with zipfile.ZipFile(path) as zf:
        (name,) = zf.namelist()
        with zf.open(name) as raw:
            yield from io.TextIOWrapper(raw, encoding=ENCODING, errors="replace", newline="\n")


def _ingest(source: str, url: str, loader: Loader, settings: Settings, backfill: bool) -> int:
    """Load one flat file and log the run in ingest_runs. Returns rows added.

    Backfill loads every row from the cached file. A daily run downloads a fresh copy (the
    NHTSA API cannot list complaints by date) and loads rows from the last watermark on.
    """
    path = download(url, settings.data_dir / url.rsplit("/", 1)[-1], force=not backfill)
    dsn = settings.database_url.replace("+psycopg", "", 1)
    with psycopg.connect(dsn) as conn:
        since = None if backfill else last_watermark(conn, source)
        run_id = conn.execute(
            "INSERT INTO ingest_runs (source) VALUES (%s) RETURNING id", (source,)
        ).fetchone()[0]  # type: ignore[index]
        conn.commit()  # the run row survives even if the load fails
        try:
            added, skipped, watermark = loader(conn, _zip_lines(path), since)
            conn.execute(
                "UPDATE ingest_runs SET finished_at = now(), status = 'ok', rows_added = %s,"
                " watermark = %s WHERE id = %s",
                (added, watermark, run_id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            conn.execute(
                "UPDATE ingest_runs SET finished_at = now(), status = 'failed' WHERE id = %s",
                (run_id,),
            )
            conn.commit()
            raise
    print(f"{source}: {added} added, {skipped} lines skipped, watermark {watermark}")
    return added


def ingest_nhtsa(backfill: bool = False, settings: Settings | None = None) -> int:
    """Load NHTSA complaints and recalls. Returns total rows added."""
    settings = settings or Settings()
    added = _ingest("nhtsa_complaints", CMPL_URL, load_complaints, settings, backfill)
    return added + _ingest("nhtsa_recalls", RCL_URL, load_recalls, settings, backfill)


if __name__ == "__main__":
    import sys

    ingest_nhtsa(backfill="--backfill" in sys.argv)
