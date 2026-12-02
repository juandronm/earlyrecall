"""EarlyRecall: find product-safety defects in public complaint data before the official recall."""

import argparse
from datetime import date
from importlib.metadata import version

__version__ = version("earlyrecall")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="earlyrecall")
    parser.add_argument("--version", action="version", version=f"earlyrecall {__version__}")
    commands = parser.add_subparsers(dest="command")
    ingest = commands.add_parser("ingest", help="load complaints and recalls into Postgres")
    ingest.add_argument("--source", choices=["nhtsa"], default="nhtsa")
    ingest.add_argument(
        "--backfill", action="store_true", help="load the cached full history (no re-download)"
    )
    embed = commands.add_parser("embed", help="bge-m3 embeddings for complaints that have none")
    embed.add_argument("--limit", type=int, help="embed at most N complaints (smoke run)")
    classify = commands.add_parser("classify", help="component + severity labels (ModernBERT)")
    classify.add_argument("--limit", type=int, help="label at most N complaints (smoke run)")
    extract = commands.add_parser("extract", help="GLiNER entities for complaints that have none")
    extract.add_argument("--limit", type=int, help="extract at most N complaints (smoke run)")
    cluster = commands.add_parser("cluster", help="rebuild candidate-defect clusters (HDBSCAN)")
    cluster.add_argument(
        "--as-of", type=date.fromisoformat, default=date.today(), help="YYYY-MM-DD, default today"
    )
    backtest = commands.add_parser("backtest", help="replay weekly signals over past dates")
    backtest.add_argument("--start", type=date.fromisoformat, default=date(2019, 1, 6))
    backtest.add_argument("--end", type=date.fromisoformat, default=date(2024, 12, 29))
    backtest.add_argument(
        "--match", metavar="SIGNALS_JSONL", help="match a saved signals file to recalls instead"
    )
    args = parser.parse_args(argv)

    if args.command == "ingest":
        # imported here, so --version skips loading psycopg/httpx (~0.5 s)
        from earlyrecall.ingest.nhtsa import ingest_nhtsa

        ingest_nhtsa(backfill=args.backfill)
    elif args.command == "cluster":
        import psycopg

        from earlyrecall.config import Settings
        from earlyrecall.enrich.cluster import label_clusters, load_corpus, save_clusters

        with psycopg.connect(Settings().database_url.replace("+psycopg", "", 1)) as conn:
            clusters = label_clusters(conn, load_corpus(conn), args.as_of)
            save_clusters(conn, args.as_of, clusters)
        print(f"{len(clusters):,} clusters as of {args.as_of}")
    elif args.command == "backtest" and args.match:
        import json
        from datetime import timedelta
        from pathlib import Path
        from typing import Any

        import psycopg
        from psycopg.rows import dict_row

        from earlyrecall.backtest import summarize
        from earlyrecall.config import Settings
        from earlyrecall.signal import WINDOW

        src = Path(args.match)
        try:  # the file name holds the range the backtest stepped over
            prefix, first, last = src.stem.rsplit("_", 2)
            start, end = date.fromisoformat(first), date.fromisoformat(last)
        except ValueError:
            prefix = ""
        if prefix != "backtest_signals":
            raise SystemExit(f"{src.name}: expected a backtest_signals_<start>_<end>.jsonl file")
        records = [json.loads(line) for line in src.open()]
        # files from before candidates were saved hold only signals, and no base rate
        signals = [r for r in records if r.get("signal", True)]
        candidates = records if records and "signal" in records[0] else None
        # files from before candidates had a model year: look the years up by complaint
        odinos = list({o for r in records if "model_year" not in r for o in r["odinos"]})
        with (
            psycopg.connect(Settings().database_url.replace("+psycopg", "", 1)) as conn,
            conn.cursor(row_factory=dict_row) as cur,
        ):
            # the answer key may look past as_of: recalls are only read here, to score signals.
            # All of them: match_recalls applies the date window, whatever range the file covers.
            cur.execute(
                "SELECT campaign_no, make, model, model_year, component, received_date,"
                " influenced_by, potentially_affected FROM recalls"
            )
            recalls = cur.fetchall()
            cur.execute(
                "SELECT odino, model_year, visible_date FROM complaints"
                " WHERE odino = ANY(%s) AND model_year IS NOT NULL",
                (odinos,),
            )
            seen: dict[str, list[tuple[int, date]]] = {}
            for row in cur:
                seen.setdefault(row["odino"], []).append((row["model_year"], row["visible_date"]))

        def recent_years(s: dict[str, Any]) -> set[int]:
            """The record's model year; in older files, those of its complaints visible in its
            last WINDOW weeks."""
            if "model_year" in s:
                return {s["model_year"]}
            week_end = date.fromisoformat(s["as_of"])
            return {
                y
                for o in s["odinos"]
                for y, visible in seen.get(o, [])
                if week_end - timedelta(weeks=WINDOW) < visible <= week_end
            }

        matches, report = summarize(signals, recalls, recent_years, start, end, candidates)
        out = src.with_name(src.name.replace("signals", "matches", 1))
        out.write_text("".join(json.dumps(m) + "\n" for m in matches))
        report_path = src.with_name(f"backtest_report_{start}_{end}.json")
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        print(f"-> {out}, {report_path}")
    elif args.command == "backtest":
        import json
        from pathlib import Path

        import psycopg

        from earlyrecall.backtest import run_backtest
        from earlyrecall.config import Settings
        from earlyrecall.enrich.cluster import load_corpus

        with psycopg.connect(Settings().database_url.replace("+psycopg", "", 1)) as conn:
            corpus = load_corpus(conn)
        out = Path("evals/reports") / f"backtest_signals_{args.start}_{args.end}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        # "x": never overwrite an earlier run's results; delete the file to run the range again
        with out.open("x") as f:  # one line per signal as found: a crash keeps what is done
            for s in run_backtest(corpus, args.start, args.end):
                f.write(json.dumps(s) + "\n")
                f.flush()
                n += 1
        print(f"{n:,} candidates from {args.start} to {args.end} -> {out}")
    elif args.command in ("embed", "classify", "extract"):
        import psycopg

        from earlyrecall.config import Settings

        url = Settings().database_url.replace("+psycopg", "", 1)
        with psycopg.connect(url, autocommit=True) as conn:  # each chunk commits on its own
            if args.command == "embed":
                from earlyrecall.enrich.embed import embed_pending, load_bge_m3

                embed_pending(conn, load_bge_m3(), limit=args.limit)
            elif args.command == "extract":
                from earlyrecall.enrich.extract import extract_pending, load_gliner

                extract_pending(conn, load_gliner(), limit=args.limit)
            else:
                from earlyrecall.enrich.classify import classify_pending, load_classifier

                classify_pending(conn, load_classifier(), limit=args.limit)
    else:
        print(f"earlyrecall {__version__}")
