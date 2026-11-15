import pytest

import earlyrecall
from earlyrecall.ingest import nhtsa


@pytest.mark.parametrize(
    ("argv", "backfill"),
    [(["ingest"], False), (["ingest", "--source", "nhtsa", "--backfill"], True)],
)
def test_ingest_dispatches(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], backfill: bool
) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(nhtsa, "ingest_nhtsa", lambda backfill: calls.append(backfill))
    earlyrecall.main(argv)
    assert calls == [backfill]


def test_unknown_source_is_refused() -> None:
    with pytest.raises(SystemExit) as exc:
        earlyrecall.main(["ingest", "--source", "fda"])
    assert exc.value.code == 2


def test_no_command_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    earlyrecall.main([])
    assert capsys.readouterr().out == f"earlyrecall {earlyrecall.__version__}\n"
