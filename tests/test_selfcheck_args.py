"""The installed copy's self-check takes an optional number of animals (the social test)."""

from vole.app import main as main_module
from vole.app import selfcheck


def test_self_check_passes_the_number_of_animals(monkeypatch):
    calls = []
    monkeypatch.setattr(selfcheck, "self_check", lambda *a: calls.append(a) or 0)
    assert main_module.main(["vole", "--self-check", "v.mp4", "fit.json", "out"]) == 0
    assert main_module.main(["vole", "--self-check", "v.mp4", "fit.json", "out", "2"]) == 0
    assert calls == [("v.mp4", "fit.json", "out", 1), ("v.mp4", "fit.json", "out", 2)]
