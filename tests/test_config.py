from pathlib import Path

import pytest

from earlyrecall.config import Settings


def test_settings_read_prefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EARLYRECALL_DATABASE_URL", "postgresql+psycopg://u:p@h:1/d")
    monkeypatch.setenv("EARLYRECALL_DATA_DIR", "/tmp/x")
    s = Settings(_env_file=None)
    assert s.database_url == "postgresql+psycopg://u:p@h:1/d"
    assert s.data_dir == Path("/tmp/x")
