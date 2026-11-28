from cupellum.config import env


def test_env_prefers_new_name_then_legacy_then_default(monkeypatch):
    monkeypatch.delenv("CUPELLUM_X", raising=False)
    monkeypatch.delenv("SOULFLAME_X", raising=False)
    assert env("X", "d") == "d"
    monkeypatch.setenv("SOULFLAME_X", "legacy")
    assert env("X", "d") == "legacy"
    monkeypatch.setenv("CUPELLUM_X", "new")
    assert env("X", "d") == "new"
