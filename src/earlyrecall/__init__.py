"""EarlyRecall: find product-safety defects in public complaint data before the official recall."""

import argparse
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
    args = parser.parse_args(argv)

    if args.command == "ingest":
        # imported here, so --version skips loading psycopg/httpx (~0.5 s)
        from earlyrecall.ingest.nhtsa import ingest_nhtsa

        ingest_nhtsa(backfill=args.backfill)
    else:
        print(f"earlyrecall {__version__}")
