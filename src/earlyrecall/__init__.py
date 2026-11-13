"""EarlyRecall: find product-safety defects in public complaint data before the official recall."""

from importlib.metadata import version

__version__ = version("earlyrecall")


def main() -> None:
    print(f"earlyrecall {__version__}")
