"""NHTSA complaints backfill from the FLAT_CMPL flat file.

Field layout: https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt (tab-delimited, dates YYYYMMDD).
Run with: uv run python -m earlyrecall.ingest.nhtsa
"""

import io
import zipfile
from collections.abc import Iterable, Iterator
from datetime import date
from pathlib import Path

import httpx
import psycopg

from earlyrecall.config import Settings

CMPL_URL = "https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip"
ENCODING = "utf-8"  # checked: every non-ASCII line in the file decodes as UTF-8

# Table columns in the order parse_complaint returns them (visible_date is computed by Postgres).
COLUMNS = (
    "cmplid", "odino", "mfr_name", "make", "model", "model_year", "crash", "fail_date", "fire",
    "injured", "deaths", "component", "state", "vin", "added_date", "received_date", "miles",
    "description", "complaint_type",
)  # fmt: skip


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


def parse_complaint(line: str) -> tuple[object, ...] | None:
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


def load_complaints(conn: psycopg.Connection, lines: Iterable[str]) -> tuple[int, int, date | None]:
    """COPY lines into a staging table, then insert new cmplids. Does not commit.

    Returns (rows added, lines skipped, max added_date seen).
    """
    cols = ", ".join(COLUMNS)
    skipped = 0
    with conn.cursor() as cur:
        cur.execute(
            f"CREATE TEMP TABLE stage_complaints AS SELECT {cols} FROM complaints WITH NO DATA"
        )
        with cur.copy(f"COPY stage_complaints ({cols}) FROM STDIN") as copy:
            for line in lines:
                row = parse_complaint(line)
                if row is None:
                    skipped += 1
                else:
                    copy.write_row(row)
        # shortcut: CMPLID rows can be edited by NHTSA later and DO NOTHING keeps the first
        # version; switch to DO UPDATE when the daily ingest needs to pick up edits.
        cur.execute(
            f"INSERT INTO complaints ({cols}) SELECT {cols} FROM stage_complaints"
            " ON CONFLICT (cmplid) DO NOTHING"
        )
        added = cur.rowcount
        cur.execute("SELECT max(added_date) FROM stage_complaints")
        watermark = cur.fetchone()[0]  # type: ignore[index]
        cur.execute("DROP TABLE stage_complaints")
    return added, skipped, watermark


def download(url: str, dest: Path) -> Path:
    """Download url to dest unless it is already there. Writes to .part first so a cut-off
    download is never mistaken for a complete file."""
    if dest.exists():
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


def backfill_complaints(settings: Settings | None = None) -> int:
    """Load the full complaint history and log the run in ingest_runs. Returns rows added."""
    settings = settings or Settings()
    path = download(CMPL_URL, settings.data_dir / "FLAT_CMPL.zip")
    dsn = settings.database_url.replace("+psycopg", "", 1)
    with psycopg.connect(dsn) as conn:
        run_id = conn.execute(
            "INSERT INTO ingest_runs (source) VALUES ('nhtsa_complaints') RETURNING id"
        ).fetchone()[0]  # type: ignore[index]
        conn.commit()  # the run row survives even if the load fails
        try:
            added, skipped, watermark = load_complaints(conn, _zip_lines(path))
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
    print(f"complaints: {added} added, {skipped} lines skipped, watermark {watermark}")
    return added


if __name__ == "__main__":
    backfill_complaints()
