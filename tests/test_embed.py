import pytest

from ragscratch import embed


def test_wait_until_cool_raises_when_gpu_lost(monkeypatch):
    monkeypatch.setattr(embed, "gpu_temp", lambda: None)
    with pytest.raises(embed.GPULost):
        embed.wait_until_cool()


def test_wait_until_cool_no_wait_when_cool(monkeypatch):
    monkeypatch.setattr(embed, "gpu_temp", lambda: 60)
    assert embed.wait_until_cool() == 0.0


def test_wait_until_cool_waits_then_resumes(monkeypatch):
    temps = iter([90, 80, 70])
    monkeypatch.setattr(embed, "gpu_temp", lambda: next(temps))
    monkeypatch.setattr(embed.time, "sleep", lambda s: None)
    assert embed.wait_until_cool(log=lambda *_: None) >= 0.0


def test_wait_until_cool_raises_if_lost_while_cooling(monkeypatch):
    temps = iter([90, None])
    monkeypatch.setattr(embed, "gpu_temp", lambda: next(temps))
    monkeypatch.setattr(embed.time, "sleep", lambda s: None)
    with pytest.raises(embed.GPULost):
        embed.wait_until_cool(log=lambda *_: None)
